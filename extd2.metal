// minibwa's ksw_extd2_sse() (dual affine gaps, band, Z-drop, CIGAR) on the GPU, giving the CPU's answers byte for byte.
// The algorithm and its quirks are spelled out in ref_extd2.h (the scalar model this follows):
//   - the SSE code computes whole 16-byte blocks of each anti-diagonal, and the padding bytes leak into real cells,
//     so the arrays (u v x y x2 y2 s, the target and the reversed query) are kept per position as the SSE keeps them,
//     padding included; a score store past s[] (into the target) is never read again and is left out;
//   - the exact maximum of an anti-diagonal breaks ties the way the SSE max does (en0 first, then the 4 lanes of
//     the 32-bit loop in order, then the scalar tail).
// A call takes SEG lanes (32 / SEG calls per SIMD-group); 8-bit DP values sit in the top byte of 32-bit words
// (x v x2 u | y y2 s H per position in threadgroup memory). The passes of SEG bytes over an anti-diagonal go right
// to left: each lane reads its bytes and those at j - 1 before the pass stores, and no lane shuffles are needed.
// The direction bytes go to the call's slot in device memory, and lane 0 of the segment walks them back into a
// CIGAR. Tasks come from an atomic counter in the order ord gives; answers land at the task's own index.
#include <metal_stdlib>
using namespace metal;

#ifndef NSG
#define NSG 4                      // SIMD-groups per threadgroup
#endif
#ifndef SEG
#define SEG 32                     // lanes per call: a SIMD-group runs 32 / SEG calls side by side
#endif
#define NT (32 / SEG)
#define ROW_BARRIER() simdgroup_barrier(mem_flags::mem_threadgroup)
#ifndef T16_MAX
#define T16_MAX 256                // tlen <= T16_MAX
#endif
#define QLEN_MAX 192
#define SQ_MAX (T16_MAX + (QLEN_MAX / 16 + 1) * 16)
#define ROWS_MAX (QLEN_MAX + T16_MAX - 1)
#define NCOL16_MAX 208             // (min(qlen, tlen, w + 1) + 15) / 16 * 16 + 16
#define CIGAR_MAX 32
#define NEG_INF (-0x40000000)

struct Task {
	uint   q_off, t_off;           // in seq
	ushort qlen, tlen;
	short  w, zdrop, end_bonus;
	ushort flag;
};

struct Params {
	int  q, e, q2, e2;             // already ordered so that q + e <= q2 + e2
	int  sc_mch, sc_mis, sc_N, max_sc;
	int  m, long_thres, long_diff;
	uint n_tasks, slot_bytes, pad;
};

// out, per task: max, zdropped, max_q, max_t, mqe, mqe_t, mte, mte_q, score, reach_end, n_cigar (-1: longer than
// CIGAR_MAX), cigar[CIGAR_MAX]
#define OUT_N (11 + CIGAR_MAX)

// An 8-bit DP value is kept in the top byte of a 32-bit register (low 24 bits zero): adding and subtracting in
// unsigned arithmetic then wraps exactly as the SSE epi8 operations do, and signed compares, max and min order
// the values as int8. No masking per operation.
static inline int  B8(char c) { return as_type<int>(uint(uchar(c)) << 24); }
static inline char C8(int x) { return as_type<char>(uchar(as_type<uint>(x) >> 24)); }
static inline int  R8(int x) { return int(C8(x)); }
static inline int  ad(int a, int b) { return as_type<int>(as_type<uint>(a) + as_type<uint>(b)); }
static inline int  sb(int a, int b) { return as_type<int>(as_type<uint>(a) - as_type<uint>(b)); }
static inline int  S8(int v) { return as_type<int>(uint(v) << 24); }   // a small constant into the top byte
static inline int asr1(int x) { return x >= 0 ? x >> 1 : ~((~x) >> 1); }   // floor(x / 2)

// max and the smallest key at that max over the SEG lanes of a segment
static inline int seg_max(int v)
{
#if SEG == 32
	return simd_max(v);
#else
	for (ushort o = SEG / 2; o > 0; o >>= 1) v = max(v, simd_shuffle_xor(v, o));
	return v;
#endif
}
static inline int seg_min(int v)
{
#if SEG == 32
	return simd_min(v);
#else
	for (ushort o = SEG / 2; o > 0; o >>= 1) v = min(v, simd_shuffle_xor(v, o));
	return v;
#endif
}

kernel void extd2(device const uchar *seq     [[buffer(0)]],
                  device const Task  *tasks   [[buffer(1)]],
                  constant Params    &P       [[buffer(2)]],
                  device int         *out     [[buffer(3)]],
                  device uchar       *scratch [[buffer(4)]],
                  device atomic_uint *next    [[buffer(5)]],
                  device const uint  *ord     [[buffer(6)]],
                  uint sg   [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]],
                  uint tg   [[threadgroup_position_in_grid]])
{
	const int seg = lane / SEG, sl = lane % SEG, seg0 = seg * SEG;
	// the DP bytes are kept as 32-bit words already in the top-byte form: u, v, x, y | x2, y2, s, H (H as is)
	threadgroup int4  A_all[NSG * NT][T16_MAX];
	threadgroup int4  B_all[NSG * NT][T16_MAX];
	threadgroup uchar SQ_all[NSG * NT][SQ_MAX];   // target (T16 bytes), then the query reversed
	threadgroup int4  *A = A_all[sg * NT + seg];
	threadgroup int4  *Bv = B_all[sg * NT + seg];
	threadgroup uchar *SQ = SQ_all[sg * NT + seg];
	device uchar *pm = scratch + (ulong)((tg * NSG + sg) * NT + seg) * P.slot_bytes;
	device short *offs = (device short*)(pm + ROWS_MAX * NCOL16_MAX);   // off[r], then off_end[r] at + ROWS_MAX
	const int q = P.q, e = P.e, q2 = P.q2, e2 = P.e2, qe = q + e, qe2 = q2 + e2, m1 = P.m - 1;
	const int qS = S8(q), q2S = S8(q2), qeS = S8(qe), qe2S = S8(qe2);
	const int mchS = S8(P.sc_mch), misS = S8(P.sc_mis), scNS = S8(P.sc_N);

	for (;;) {
		uint idx0 = 0;
		if (lane == 0) idx0 = atomic_fetch_add_explicit(next, (uint)NT, memory_order_relaxed);
		idx0 = simd_broadcast_first(idx0);
		if (idx0 >= P.n_tasks) break;
		const uint idx = idx0 + seg;
		const bool have = idx < P.n_tasks;
		const uint tid = have ? ord[idx] : 0;
		const Task T = tasks[tid];
		const int qlen = have ? T.qlen : 1, tlen = have ? T.tlen : 1, zdrop = T.zdrop, end_bonus = T.end_bonus, flag = T.flag;
		const bool approx = flag & 0x08, right = flag & 0x02, extz = flag & 0x40, revc = flag & 0x80;
		const int w = T.w < 0 ? max(tlen, qlen) : T.w;
		const int tlen_ = (tlen + 15) / 16, T16 = tlen_ * 16, qlen_ = (qlen + 15) / 16;
		const int ncol16 = ((min(min(qlen, tlen), w + 1) + 15) / 16 + 1) * 16;
		device int *o = out + (ulong)tid * OUT_N;

		if (have) {
			for (int i = sl; i < T16; i += SEG) {
				A[i] = int4(-qeS, -qeS, -qe2S, -qeS), Bv[i] = int4(-qeS, -qe2S, 0, NEG_INF);   // x v x2 u | y y2 s H
			}
			for (int i = sl; i < T16 + (qlen_ + 1) * 16; i += SEG)
				SQ[i] = i < tlen ? seq[T.t_off + i] : i < T16 ? 0 : i - T16 < qlen ? seq[T.q_off + (qlen - 1 - (i - T16))] : 0;
		}
		simdgroup_barrier(mem_flags::mem_threadgroup);

		int ez_max = 0, zdropped = 0, max_q = -1, max_t = -1, mqe = NEG_INF, mqe_t = -1, mte = NEG_INF, mte_q = -1;
		int score = NEG_INF, reach_end = 0;
		int last_st = -1, last_en = -1, last_max_H = 0, H0 = 0, last_H0_t = 0;
		bool done = !have;
		const int cut = right ? -1 : 0;
		uint prow = 0;   // r * ncol16

		for (int r = 0;; ++r) {
			if (r >= qlen + tlen - 1) done = true;
			int st = 0, en = tlen - 1, st0 = 0, en0 = 0, lv = 0, cx = 0, cv = 0, cx2 = 0, send = 0, n = 0, qb = 0, en1 = 0, Hm1 = 0;
			if (!done) {
				if (st < r - qlen + 1) st = r - qlen + 1;
				if (en > r) en = r;
				if (st < ((r - w + 1) >> 1)) st = (r - w + 1) >> 1;   // >> on int is arithmetic in Metal: floor
				if (en > ((r + w) >> 1)) en = (r + w) >> 1;
				if (st > en) zdropped = 1, done = true;
			}
#if SEG == 32
			if (done) break;   // uniform
#else
			if (simd_all(done)) break;
#endif
			if (!done) {
				st0 = st, en0 = en;
				st = st & ~15, en = ((en + 16) & ~15) - 1;   // st, en >= 0 here
				lv = r == 0 ? -qe : r < P.long_thres ? -e : r == P.long_thres ? P.long_diff : -e2;
				if (st > 0 && st - 1 >= last_st && st - 1 <= last_en) {
					const int4 a4 = A[st - 1];
					cx = a4.x, cv = a4.y, cx2 = a4.z;
				} else cx = -qeS, cv = st > 0 ? -qeS : S8(lv), cx2 = -qe2S;
				// scores are stored in 16-byte steps from st0: up to 15 bytes past en0. A store past s[] (into the
				// target) is never read again (it lands below st0, and st0 only grows), so it is left out.
				send = min(st0 + ((en0 - st0) & ~15) + 16, T16) - 1;
				n = max(en, send) - st + 1, qb = T16 + (qlen - 1 - r);
				en1 = st0 + ((en0 - st0) & ~3);
				Hm1 = !approx && r > 0 && en0 > 0 ? Bv[en0 - 1].w : 0;   // the old H[en0 - 1]
			}
			ROW_BARRIER();
			if (!done && sl == 0 && en >= r) {   // the boundary at position r, before the cells read it
				int4 a4 = A[r], b4 = Bv[r];
				a4.w = S8(lv), b4.x = -qeS, b4.y = -qe2S;
				A[r] = a4, Bv[r] = b4;
			}
			ROW_BARRIER();
			device uchar *pr = pm + prow;
			prow += (uint)ncol16;
			int lmax = INT_MIN, lkey = INT_MAX;
#if SEG == 32
			const int nloop = n;
#else
			const int nloop = simd_max(n);
#endif
			// The passes of SEG bytes go right to left: a lane reads its own bytes and the byte at j - 1 from
			// threadgroup memory, all before the barrier and the stores, and a pass to the left has not stored yet.
			// So no lane-to-lane shuffles and no carry from lane SEG - 1 (shuffles cost a third of the time).
			for (int base = ((nloop - 1) / SEG) * SEG; base >= 0; base -= SEG) {
				const int i = base + sl, j = st + i;
				const bool act = i < n, core = j <= en;
				int4 a4 = int4(0), b4 = int4(0), am = int4(0);
				if (act) {
					a4 = A[j], b4 = Bv[j];
					if (i > 0) am = A[j - 1];   // x, v, x2 at j - 1 in one word
				}
				const int ut = a4.w, yo = b4.x, y2o = b4.y;
				const int xt1 = i == 0 ? cx : am.x, vt1 = i == 0 ? cv : am.y, x2t1 = i == 0 ? cx2 : am.z;
				int z = b4.z;
				if (act && j >= st0 && j <= send) {
					const int ta = SQ[j], qa = SQ[qb + j];
					z = (ta == m1 || qa == m1) ? scNS : ta == qa ? mchS : misS;
				}
				ROW_BARRIER();
				if (act && core) {
					const int s_new = z;
					int a = ad(xt1, vt1), b = ad(yo, ut), a2 = ad(x2t1, vt1), b2 = ad(y2o, ut), d, tmp;
					if (!right) {
						d = a > z ? 1 : 0;   z = max(z, a);
						d = b > z ? 2 : d;   z = max(z, b);
						d = a2 > z ? 3 : d;  z = max(z, a2);
						d = b2 > z ? 4 : d;  z = max(z, b2);
					} else {
						d = z > a ? 0 : 1;   z = max(z, a);
						d = z > b ? d : 2;   z = max(z, b);
						d = z > a2 ? d : 3;  z = max(z, a2);
						d = z > b2 ? d : 4;  z = max(z, b2);
					}
					z = min(z, mchS);
					const int un = sb(z, vt1), vn = sb(z, ut);
					tmp = sb(z, qS),  a = sb(a, tmp),  b = sb(b, tmp);
					tmp = sb(z, q2S), a2 = sb(a2, tmp), b2 = sb(b2, tmp);
					const bool ca = a > cut, cb = b > cut, ca2 = a2 > cut, cb2 = b2 > cut;   // > 0, or >= 0 when right
					A[j] = int4(sb(ca ? a : 0, qeS), vn, sb(ca2 ? a2 : 0, qe2S), un);
					int hw = b4.w;
					d |= (ca ? 0x08 : 0) | (cb ? 0x10 : 0) | (ca2 ? 0x20 : 0) | (cb2 ? 0x40 : 0);
					pr[i] = (uchar)d;
					if (!approx && j >= st0 && j <= en0) {
						const bool sp = r > 0 && en0 > 0 && j == en0;   // H[en0] comes from the old H[en0 - 1]
						const int h = sp ? Hm1 + R8(un) : (r == 0 ? -qe : hw) + R8(vn);
						hw = h;
						const int key = j == en0 ? j : j < en1 ? (1 + ((j - st0) & 3)) << 16 | j : 5 << 16 | j;
						if (h > lmax || (h == lmax && key < lkey)) lmax = h, lkey = key;
					}
					Bv[j] = int4(sb(cb ? b : 0, qeS), sb(cb2 ? b2 : 0, qe2S), s_new, hw);
				} else if (act) {
					Bv[j] = int4(b4.x, b4.y, z, b4.w);   // a score past the aligned range
				}
			}
			if (!done && sl == 0) offs[r] = (short)st, offs[ROWS_MAX + r] = (short)en;
			const int max_H = seg_max(lmax);
			const int mt = seg_min(lmax == max_H ? lkey : INT_MAX) & 0xffff;
			ROW_BARRIER();
			const int Hen = !done && !approx ? Bv[en0].w : 0, Hst = !done && !approx ? Bv[st0].w : 0;
			ROW_BARRIER();
			if (!done) {
				if (!approx) {
					if (en0 == tlen - 1 && Hen > mte) mte = Hen, mte_q = r - en0;
					if (r - st0 == qlen - 1 && Hst > mqe) mqe = Hst, mqe_t = st0;
					// ksw_apply_zdrop()
					if (max_H > ez_max) {
						ez_max = max_H, max_t = mt, max_q = r - mt;
					} else if (mt >= max_t && r - mt >= max_q) {
						const int tl = mt - max_t, ql = (r - mt) - max_q, l = tl > ql ? tl - ql : ql - tl;
						if (zdrop >= 0 && ez_max - max_H > zdrop + l * e2) zdropped = 1, done = true;
					}
					if (!done) {
						if (r == qlen + tlen - 2 && en0 == tlen - 1) score = Hen;
						if (extz) {
							const int rH = max(last_max_H, max_H);
							const int rq = qlen - (r - st0), rt = tlen - en0;
							const int rm = rq >= tlen - st0 ? tlen - st0 : rt >= qlen - (r - en0) ? qlen - (r - en0) : tlen + qlen - 1 - r;
							if (rH + rm * P.max_sc + end_bonus < ez_max) done = true;
						}
						last_max_H = max_H;
					}
				} else {
					if (r > 0) {
						if (last_H0_t >= st0 && last_H0_t <= en0 && last_H0_t + 1 >= st0 && last_H0_t + 1 <= en0) {
							const int d0 = R8(A[last_H0_t].y), d1 = R8(A[last_H0_t + 1].w);
							if (d0 > d1) H0 += d0;
							else H0 += d1, ++last_H0_t;
						} else if (last_H0_t >= st0 && last_H0_t <= en0) {
							H0 += R8(A[last_H0_t].y);
						} else {
							++last_H0_t, H0 += R8(A[last_H0_t].w);
						}
					} else H0 = R8(A[0].y) - qe, last_H0_t = 0;
					if (r == qlen + tlen - 2 && en0 == tlen - 1) score = H0;
				}
				last_st = st, last_en = en;
			}
		}

		// backtrack (ksw_backtrack with is_rot = 1, min_intron_len = 0), lane 0 of the segment
		simdgroup_barrier(mem_flags::mem_device);
		if (have && sl == 0) {
			int i0 = -1, j0 = -1;
			if (!zdropped && !extz) i0 = tlen - 1, j0 = qlen - 1;
			else if (extz && mqe + end_bonus > ez_max) reach_end = 1, i0 = mqe_t, j0 = qlen - 1;
			else if (max_t >= 0 && max_q >= 0) i0 = max_t, j0 = max_q;
			int n_cigar = 0;
			device int *cg = o + 11;
			if (i0 >= 0 || j0 >= 0) {
				int i = i0, j = j0, state = 0, last_op = -1, last_len = 0;
				while (i >= 0 && j >= 0) {
					const int rr = i + j, of = offs[rr], ofe = offs[ROWS_MAX + rr];
					int force = -1, tmp;
					if (i < of) force = 2;
					if (i > ofe) force = 1;
					tmp = force < 0 ? pm[(ulong)rr * ncol16 + (i - of)] : 0;
					if (state == 0) state = tmp & 7;
					else if (!(tmp >> (state + 2) & 1)) state = 0;
					if (state == 0) state = tmp & 7;
					if (force >= 0) state = force;
					int op;
					if (state == 0) op = 0, --i, --j;
					else if (state == 1 || state == 3) op = 2, --i;
					else op = 1, --j;
					if (op == last_op) ++last_len;
					else {
						if (last_op >= 0) { if (n_cigar < CIGAR_MAX) cg[n_cigar] = last_len << 4 | last_op; ++n_cigar; }
						last_op = op, last_len = 1;
					}
				}
				if (i >= 0) { if (last_op == 2) last_len += i + 1; else { if (last_op >= 0) { if (n_cigar < CIGAR_MAX) cg[n_cigar] = last_len << 4 | last_op; ++n_cigar; } last_op = 2, last_len = i + 1; } }
				if (j >= 0) { if (last_op == 1) last_len += j + 1; else { if (last_op >= 0) { if (n_cigar < CIGAR_MAX) cg[n_cigar] = last_len << 4 | last_op; ++n_cigar; } last_op = 1, last_len = j + 1; } }
				if (last_op >= 0) { if (n_cigar < CIGAR_MAX) cg[n_cigar] = last_len << 4 | last_op; ++n_cigar; }
				if (n_cigar > CIGAR_MAX) n_cigar = -1;
				else if (!revc)
					for (int k = 0; k < n_cigar >> 1; ++k) { const int t = cg[k]; cg[k] = cg[n_cigar - 1 - k]; cg[n_cigar - 1 - k] = t; }
			}
			o[0] = ez_max, o[1] = zdropped, o[2] = max_q, o[3] = max_t, o[4] = mqe, o[5] = mqe_t;
			o[6] = mte, o[7] = mte_q, o[8] = score, o[9] = reach_end, o[10] = n_cigar;
		}
		simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
	}
}

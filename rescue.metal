// Mate-rescue local Smith-Waterman (minibwa's ksw_ll_u8_core) on the GPU, giving the same
// score, te, qe, score2 and te2 as the NEON code, byte for byte.
//
// The CPU code is Farrar's striped SW: the query, padded to 16*slen positions with a score of -1,
// is cut into 16 chunks of slen positions, one per vector lane. Two details of it change results and
// are kept here:
//   - E (a gap in the query) opens from H before the lazy-F pass, so an F that crosses a chunk
//     boundary does not feed E;
//   - the padded positions take part in each row's maximum, and so in the 2nd-best score.
// Here a task (one alignment) is 16 GPU lanes, lane c holding chunk c, and the lanes run as a
// wavefront: lane c works on target row r = step - c, and hands the row's carry to lane c+1
// with one shuffle per step. Lane 15 sees each row complete, in order, and keeps the books: it
// writes the row's maximum over the target base it has just read, which no lane reads again
// (lane c reads row step - c), so the target ends up holding the row maxima the 2nd best is
// found from. The tasks run in the order ord gives (by length, so that the lanes of a SIMD-group
// finish together); the answers land at the tasks' own indices.
#include <metal_stdlib>
using namespace metal;

#ifndef SLEN_MAX
#define SLEN_MAX 16             // query length up to 16 * SLEN_MAX
#endif
#define PAD 5                   // query code of a padded position

struct Task {
    uint   q_off, t_off;        // offsets of the query and target in seq
    ushort qlen, tlen;
    ushort minsc, pad;          // minsc: row maximum that enters the 2nd-best list
};

struct Params {
    int  gapo, gape;
    uint n_tasks;
    int  unused;
};

kernel void rescue_sw(device uchar        *seq     [[buffer(0)]],   // targets become row maxima
                      device const Task   *tasks   [[buffer(1)]],
                      constant Params     &P       [[buffer(2)]],
                      constant char       *mat     [[buffer(3)]],   // 5x5, target base * 5 + query base
                      device int          *out     [[buffer(4)]],   // score, te, qe, score2, te2
                      device const uint   *ord     [[buffer(5)]],
                      uint gid [[thread_position_in_grid]])
{
    const uint slot = gid >> 4;
    const int  c = gid & 15;                 // chunk = lane within the task
    const bool valid = slot < P.n_tasks;
    const uint task_id = valid ? ord[slot] : 0;
    const Task T = tasks[task_id];
    const int qlen = T.qlen, tlen = T.tlen;
    const int slen = (qlen + 15) >> 4;
    const int ge = P.gape, goe = P.gapo + P.gape;

    uchar qc[SLEN_MAX];
    short Hp[SLEN_MAX], E[SLEN_MAX], Hm[SLEN_MAX];
    for (int j = 0; j < SLEN_MAX; ++j) {
        int p = c * slen + j;
        qc[j] = (j < slen && p < qlen) ? seq[T.q_off + p] : PAD;
        Hp[j] = 0; E[j] = 0; Hm[j] = 0;
    }

    // every lane of the SIMD-group runs the same number of steps, so the shuffles stay in step
    const int nsteps = simd_max(valid ? tlen + 15 : 0);
    uint outFH = 0, outRM = 0;               // this lane's hand-over from the last step
    int prevH = 0;                            // H(r-1, c*slen-1), from the lane before
    int gmax = 0, te = -1, qe = 0;

    for (int s = 0; s < nsteps; ++s) {
        uint gotFH = simd_shuffle_up(outFH, 1);
        uint gotRM = simd_shuffle_up(outRM, 1);
        if (c == 0) { gotFH = 0; gotRM = 0x0000ffffu; }   // F 0, H(r,-1) 0; row max -1 at p 0
        const int r = s - c;
        if (valid && r >= 0 && r < tlen) {
            const int Fin = gotFH & 0xffff, Hin = gotFH >> 16;
            const int rmv = (short)(gotRM & 0xffff), rmp = gotRM >> 16;
            const int tb = seq[T.t_off + r];
            int diag = prevH, fm = 0, lmax = -1, lp = 0;
            // the main pass over the chunk: H before the cross-chunk F, and E, F in the chunk
            for (int j = 0; j < SLEN_MAX; ++j) {
                if (j < slen) {
                    int sc = qc[j] == PAD ? -1 : mat[tb * 5 + qc[j]];
                    int d = max(diag + sc, 0);
                    diag = Hp[j];                               // H(r-1, p) for the next position
                    int h = max(max(d, (int)E[j]), fm);
                    if (h > lmax) { lmax = h; lp = c * slen + j; }
                    int t = h - goe;
                    E[j] = (short)max(max((int)E[j] - ge, t), 0);
                    fm = max(max(fm - ge, t), 0);
                    Hm[j] = (short)h;
                }
            }
            // the lazy F: what the chunks before carry into this one
            int fc = Fin, Hlast = 0;
            for (int j = 0; j < SLEN_MAX; ++j) {
                if (j < slen) {
                    int h = max((int)Hm[j], fc);
                    Hp[j] = (short)h;
                    if (j == slen - 1) Hlast = h;               // no run-time index: the arrays stay in registers
                    fc = max(fc - ge, 0);
                }
            }
            const int Fout = max(max(fm, Fin - slen * ge), 0);
            // the row maximum so far; the lanes before hold smaller positions and win ties
            int rv = rmv, rp = rmp;
            if (lmax > rmv) { rv = lmax; rp = lp; }
            outFH = (uint)Fout | ((uint)Hlast << 16);
            outRM = (uint)(rv & 0xffff) | ((uint)rp << 16);
            prevH = Hin;
            if (c == 15) {                                      // row r is complete
                seq[T.t_off + r] = (uchar)rv;                   // the base at r is read: tb above
                if (rv > gmax) { gmax = rv; te = r; qe = rp; }
            }
        }
    }

    if (valid && c == 15) {
        // the 2nd best: runs of rows whose maximum reaches minsc, outside score rows of te
        int score2 = -1, te2 = -1;
        int low = te - gmax, high = te + gmax;                  // (score + max - 1) / max, max = 1
        int last_v = -1, last_r = -2;
        bool have = false;
        for (int r = 0; r < tlen; ++r) {
            int v = seq[T.t_off + r];
            if (v >= (int)T.minsc) {
                if (!have || last_r + 1 != r) {
                    if (have && (last_r < low || last_r > high) && last_v > score2) { score2 = last_v; te2 = last_r; }
                    last_v = v; last_r = r; have = true;
                } else if (last_v < v) { last_v = v; last_r = r; }
            }
        }
        if (have && (last_r < low || last_r > high) && last_v > score2) { score2 = last_v; te2 = last_r; }
        device int *o = out + task_id * 5;
        o[0] = gmax; o[1] = te; o[2] = qe; o[3] = score2; o[4] = te2;
    }
}

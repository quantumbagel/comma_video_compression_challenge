// Sequential patch correction on TCM's binary logit. One process per stream.
// No updates until the corresponding bit is consumed.
#include <assert.h>
#ifndef WIDTH
#define WIDTH 48
#endif
#ifndef IN
#define IN 256
#endif
#ifndef RATE
#define RATE .0015f
#endif
#ifndef BATCH
#define BATCH 128
#endif
#ifndef THR
#define THR 4294967u
#endif
#ifdef EDGE
_Static_assert(IN >= 317, "Phase-aligned features need 317 slots");
#else
_Static_assert(IN >= 250, "Patch features need 250 slots");
#endif
#define VECS 24
#define WT (IN * WIDTH + WIDTH * VECS + VECS)
static float w[WT], d[WT], mom[WT], var[WT];
static float xx[IN], hh[WIDTH], vv[VECS];
static int count, nfeat;
static float last_p;
static float damp(int dx, int dy) {
#ifdef TAPER
  int r = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
  return r <= 1 ? 2.f : r == 2 ? 1.f : r == 3 ? .65f : .4f;
#else
  return 1.f;
#endif
}
static float er[3][H + 16][W + 16];
static void learn(int bit, int frame, int y, int x) {
  float err = bit - last_p;
  er[frame % 3][y + B][x + B] = err;
  float dh[WIDTH] = {0}, dv[VECS];
  int base = IN * WIDTH + WIDTH * VECS;
  for (int j = 0; j < VECS; j++) {
    d[base + j] += err * vv[j];
    dv[j] = err * w[base + j] * (vv[j] < 0 ? .1f : 1.f);
  }
  base = IN * WIDTH;
  for (int i = 0; i < WIDTH; i++) {
    float sum = 0;
    for (int j = 0; j < VECS; j++) {
      sum += w[base + i * VECS + j] * dv[j];
      d[base + i * VECS + j] += hh[i] * dv[j];
    }
    dh[i] = sum * (hh[i] < 0 ? .1f : 1.f);
  }
  for (int i = 0; i < nfeat; i++)
    for (int j = 0; j < WIDTH; j++)
      d[i * WIDTH + j] += xx[i] * dh[j];
  if (++count % BATCH == 0) {
    float rate = RATE / sqrtf(1.f + count / 1800000.f);
    for (int i = 0; i < WT; i++) {
      float grad = d[i];
      d[i] = 0;
      mom[i] = mom[i] * .9f + .1f * grad;
      var[i] = var[i] * .99f + .01f * grad * grad;
      w[i] += rate * mom[i] / (sqrtf(var[i]) + .001f);
    }
  }
}

static uint32_t adj(uint32_t p, int frame, int y, int x, const uint8_t *cur,
                    const uint8_t *pv, const uint8_t *p2, const uint8_t *cm) {
  const int west = cur[-1];
  int z = stretch(p);
  float a = p * 0x1p-32f;
  int k = 0;
  xx[k++] = 1;
  xx[k++] = z / 768.f;
  xx[k++] = 2 * a - 1;
  xx[k++] = fabsf(a - .5f);
  xx[k++] = (x - 256) / 256.f;
  xx[k++] = (y - 200) / 64.f;
  for (int i = 0; i < 5; i++)
    xx[k++] = west == i;
  for (int i = 0; i < 5; i++)
    xx[k++] = cur[-PW] == i;
  for (int i = 0; i < 5; i++)
    xx[k++] = cm[0] == i;
  for (int i = 0; i < 5; i++)
    xx[k++] = pv[0] == i;
  for (int i = 0; i < 4; i++) {
    xx[k++] = ((x >> i) & 1) - .5f;
    xx[k++] = ((y >> i) & 1) - .5f;
  }
  // Neighborhoods are expressed as masks relative to the left class.
  // cur is restricted to earlier rows and already decoded columns.
  for (int dx = -6; dx <= -2; dx++)
    xx[k++] = (cur[dx] == west) - .5f;
  for (int dy = -5; dy < 0; dy++)
    for (int dx = -5; dx <= 5; dx++)
      xx[k++] = ((cur[dy * PW + dx] == west) - .5f) * damp(dx, dy);
  const uint8_t *maps[] = {cm, pv, p2};
  for (int m = 0; m < 3; m++) {
    int r = m == 0 ? 4 : m == 1 ? 3 : 1;
    for (int dy = -r; dy <= r; dy++)
      for (int dx = -r; dx <= r; dx++)
        xx[k++] = ((maps[m][dy * PW + dx] == west) - .5f) * damp(dx, dy);
  }
  // Recurrent error traces only use previously scored decisions.
  for (int dy = -2; dy <= 0; dy++)
    for (int dx = -3; dx <= (dy ? 3 : -1); dx++)
      xx[k++] = er[frame % 3][y + B + dy][x + B + dx] * 2;
#ifdef EDGE
  // Center phase by matching on the previous row. Predict this row's
  // boundary from the transferred preceding-map neighborhood.
  for (int m = 0; m < 2; m++) {
    const uint8_t *other = maps[m];
    for (int lag = 1; lag <= 3; lag += 2) {
      int best = 500, offset = 0;
      for (int a = -4; a <= 4; a++) {
        int cost = abs(a);
        for (int j = -4; j <= 4; j++)
          cost +=
              (cur[-lag * PW + j] != other[-lag * PW + j + a]) * (8 - abs(j));
        if (cost < best) {
          best = cost;
          offset = a;
        }
      }
      xx[k++] = best * .04f;
      xx[k++] = offset * .25f;
      for (int j = -2; j <= 2; j++)
        xx[k++] = (other[j + offset] == west) - .5f;
    }
  }
  for (int dy = -3; dy <= -1; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      xx[k++] = (cur[dy * PW + dx] == cm[dy * PW + dx]) - .5f;
      xx[k++] = (cur[dy * PW + dx] == pv[dy * PW + dx]) - .5f;
    }
  }
  for (int dy = -1; dy <= 1; dy++)
    for (int dx = -1; dx <= 1; dx++)
      xx[k++] = er[(frame + 2) % 3][y + B + dy][x + B + dx] * 2;
#endif
  assert(k <= IN);
  nfeat = k;
  if (!count) {
    uint32_t seed = 1337;
    for (int i = 0; i < WT; i++) {
      seed = 1664525 * seed + 1013904223;
      w[i] = ((seed >> 8) * 0x1p-24f - .5f) * (i < IN * WIDTH ? .4f
                                               : i < IN * WIDTH + WIDTH * VECS
                                                   ? .7f
                                                   : .02f);
    }
  }
  for (int j = 0; j < WIDTH; j++)
    hh[j] = 0;
  for (int i = 0; i < k; i++)
    for (int j = 0; j < WIDTH; j++)
      hh[j] += w[i * WIDTH + j] * xx[i];
  for (int j = 0; j < VECS; j++)
    vv[j] = 0;
  for (int i = 0; i < WIDTH; i++) {
    if (hh[i] < 0)
      hh[i] *= .1f;
    for (int j = 0; j < VECS; j++)
      vv[j] += w[IN * WIDTH + i * VECS + j] * hh[i];
  }
  float ds = 0;
  for (int j = 0; j < VECS; j++) {
    if (vv[j] < 0)
      vv[j] *= .1f;
    ds += w[IN * WIDTH + WIDTH * VECS + j] * vv[j];
  }
  if (ds > 4)
    ds = 4;
  if (ds < -4)
    ds = -4;
  uint32_t pred = squash(z + (int)roundf(ds * 256));
  last_p = pred * 0x1p-32f;
  return pred;
}
static int select_edge(int frame, int y, int x, uint32_t p) {
  // Explicitly reset this pixel's error each map, including skipped pixels.
  er[frame % 3][y + B][x + B] = 0;
  return frame >= 2 && x > 0 && y > 0 && p >= THR && (0u - p) >= THR;
}

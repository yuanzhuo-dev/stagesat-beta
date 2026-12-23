#ifndef _XSAT_H_
#define _XSAT_H_
//MUST BE NEAGATIVE!!
#define EPSILON 0
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <inttypes.h>

double DLE(double x,double y);
double DLT(double x,double y);
double DGT(double x,double y);
double DGE(double x,double y);
double DEQ(double x,double y);
double DNE(double x,double y);

// Float32 functions
double DLE_f32(float x, float y);
double DLT_f32(float x, float y);
double DGT_f32(float x, float y);
double DGE_f32(float x, float y);
double DEQ_f32(float x, float y);
double DNE_f32(float x, float y);
double ulp_f32(float x, float y);

double  BAND(double x,double y);
double  BOR(double x,double y);
float TR32(double x);
double MAX(double a, double b);

double ulp(double x, double y) {
if (!isfinite(x) || !isfinite(y)) return INFINITY;
  return (x-y)*(x-y);
}

double ulp_f32(float x, float y) {
  if (!isfinite(x) || !isfinite(y)) return INFINITY;
  return (double) (x-y)*(x-y);
}

double DLE_f32(float x, float y) {
  return x <= y ? 0.0 : ulp_f32(x, y);
}

double DLT_f32(float x, float y) {
  return x < y ? 0.0 : ulp_f32(x, y) + 1.0;
}

double DGE_f32(float x, float y) {
  return DLE_f32(y, x);
}

double DGT_f32(float x, float y) {
  return DLT_f32(y, x);
}

static inline int smt_eq(double x, double y) {
  if (isnan(x) && isnan(y)) return 1;
  if (x == 0.0 && y == 0.0) return signbit(x) == signbit(y);
  return x == y;
}
static inline int smt_eq_f32(float x, float y) {
  if (isnan(x) && isnan(y)) return 1;
  if (x == 0.0f && y == 0.0f) return signbit(x) == signbit(y);
  return x == y;
}

double DEQ_f32(float x, float y) {
  return (x == y) ? 0.0 : ulp_f32(x, y);
}

double DNE_f32(float x, float y) {
  return (x == y) ? 1.0 : 0.0;
}

double DSMT_EQ_f32(float x, float y) {
  return smt_eq_f32(x, y) ? 0.0 : ulp_f32(x, y);
}

double DSMT_NE_f32(float x, float y) {
  return smt_eq_f32(x, y) ? 1.0 : 0.0;
}

double DLE(double x,double y){
    return x <= y ? 0.0 : ulp(x,y);
}

double DLT(double x,double y){
  return x < y ? 0.0 : ulp(x,y) + 1.0;
}

double DGE(double x,double y)  {
   return DLE(y, x);
}
double  DGT(double x,double y)  {
  return DLT(y, x);
}
double DEQ(double x, double y){
  return (x == y) ? 0.0 : ulp(x, y);
}
double DNE(double x, double y) {
  return (x == y) ? 1.0 : 0.0;
}
double DSMT_EQ(double x, double y) {
  return smt_eq(x, y) ? 0.0 : ulp(x, y);
}
double DSMT_NE(double x, double y) {
  return smt_eq(x, y) ? 1.0 : 0.0;
}

#define MIN(a, b) (((a) < (b)) ? (a) : (b))
double MAX(double a, double b) {
  if (!isfinite(a) || !isfinite(b)) return INFINITY;
  return (((a) > (b)) ? (a) : (b));
}
double  BAND(double x, double y){return x + y;}
//double  BAND(double x, double y){return MAX(x, y);}
double  BOR(double x, double y){return x * y;}

//#endif
float TR32(double x){
  return (float)x;
}
#endif


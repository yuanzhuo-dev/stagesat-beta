class CodeTemplate:
    """Manages C code templates with hybrid objective support."""

    @staticmethod
    def get_template():
        return """#include <Python.h>
    #include "stagesat.h"
    #include <math.h>
    #include <fenv.h>

    %(matrix_functions)s

    static inline double stagesat_pow_int(double v, int p) {
      if (p == 1) return v;
      if (p == 2) return v * v;
      if (p == 3) return v * v * v;
      double res = 1.0;
      double base = v;
      int e = p;
      while (e > 0) {
        if (e & 1) res *= base;
        base *= base;
        e >>= 1;
      }
      return res;
    }

    static double R_c(const double* __stagesat_x) {
      %(array_loads)s
      %(x_body)s
      %(rm_restore)s

      %(objective_computation)s
      return %(x_expr)s;
    }

    static PyObject* R(PyObject* self, PyObject *args){
      %(var_declarations)s
      if (!PyArg_ParseTuple(args,"%(parse_formats)s", %(var_refs)s))
        return NULL;
      double __stagesat_arr[%(x_dim)s];
      %(pack_array)s
      return PyFloat_FromDouble(R_c(__stagesat_arr));
    }

    static PyObject* R_buf(PyObject* self, PyObject* arg) {
      Py_buffer view;
      if (PyObject_GetBuffer(arg, &view, PyBUF_CONTIG_RO) < 0)
        return NULL;
      if (view.len < (Py_ssize_t)(%(x_dim)s * sizeof(double))) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Input buffer too small");
        return NULL;
      }
      double res = R_c((const double*)view.buf);
      PyBuffer_Release(&view);
      return PyFloat_FromDouble(res);
    }

    static PyObject* R_pow_buf(PyObject* self, PyObject* args) {
      PyObject* arr;
      int p;
      if (!PyArg_ParseTuple(args, "Oi", &arr, &p))
        return NULL;
      Py_buffer view;
      if (PyObject_GetBuffer(arr, &view, PyBUF_CONTIG_RO) < 0)
        return NULL;
      if (view.len < (Py_ssize_t)(%(x_dim)s * sizeof(double))) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Input buffer too small");
        return NULL;
      }
      const double* raw = (const double*)view.buf;
      double res;
      if (p == 1) {
        res = R_c(raw);
      } else {
        double tmp[%(x_dim)s];
        for (int k = 0; k < %(x_dim)s; ++k) {
          tmp[k] = stagesat_pow_int(raw[k], p);
        }
        res = R_c(tmp);
      }
      PyBuffer_Release(&view);
      return PyFloat_FromDouble(res);
    }

    static inline double r_DEQ(double x, double y) { return (!isfinite(x) || !isfinite(y)) ? 1e30 : (x - y); }
    static inline double r_DLE(double x, double y) { return (!isfinite(x) || !isfinite(y)) ? 1e30 : (x <= y ? 0.0 : (x - y)); }
    static inline double r_DLT(double x, double y) { return (!isfinite(x) || !isfinite(y)) ? 1e30 : (x < y ? 0.0 : (x - y) + 1.0); }
    static inline double r_DGE(double x, double y) { return r_DLE(y, x); }
    static inline double r_DGT(double x, double y) { return r_DLT(y, x); }
    static inline double r_DNE(double x, double y) { return (!isfinite(x) || !isfinite(y)) ? 1e30 : ((x == y) ? 1.0 : 0.0); }
    static inline double r_BAND(double x, double y) { return hypot(x, y); }
    static inline double r_BOR(double x, double y) { return x * y; }

    static void eval_res_relax(const double* __stagesat_x, double* __stagesat_out) {
      %(relax_array_loads)s
      %(relax_body)s
      %(relax_stores)s
      %(relax_rm_restore)s
    }

    static PyObject* R_vec(PyObject* self, PyObject* args) {
      PyObject *x_obj, *out_obj;
      if (!PyArg_ParseTuple(args, "OO", &x_obj, &out_obj))
        return NULL;
      Py_buffer xv, ov;
      if (PyObject_GetBuffer(x_obj, &xv, PyBUF_CONTIG_RO) < 0)
        return NULL;
      if (PyObject_GetBuffer(out_obj, &ov, PyBUF_WRITABLE) < 0) {
        PyBuffer_Release(&xv);
        return NULL;
      }
      if (xv.len < (Py_ssize_t)(%(x_dim)s * sizeof(double)) || ov.len < (Py_ssize_t)(%(n_res)s * sizeof(double))) {
        PyBuffer_Release(&xv);
        PyBuffer_Release(&ov);
        PyErr_SetString(PyExc_ValueError, "Buffer too small");
        return NULL;
      }
      eval_res_relax((const double*)xv.buf, (double*)ov.buf);
      PyBuffer_Release(&xv);
      PyBuffer_Release(&ov);
      Py_RETURN_NONE;
    }

    static PyMethodDef methods[] = {
      {"R", R, METH_VARARGS, NULL},
      {"R_buf", R_buf, METH_O, NULL},
      {"R_pow_buf", R_pow_buf, METH_VARARGS, NULL},
      {"R_vec", R_vec, METH_VARARGS, NULL},
      {NULL, NULL, 0, NULL}
    };

    static struct PyModuleDef moduledef = {
      PyModuleDef_HEAD_INIT,
      #ifdef MODULE_NAME
        MODULE_NAME,
      #else
        "foo",
      #endif
      NULL,
      -1,
      methods,
      NULL,
      NULL,
      NULL,
      NULL,
    };

    PyMODINIT_FUNC
    PyInit_foo(void)
    {
      PyObject* module = PyModule_Create(&moduledef);
      if (module == NULL)
        return NULL;

      PyModule_AddIntConstant(module, "dim", %(x_dim)s);
      PyModule_AddObject(module, "R_c_capsule", PyCapsule_New((void*)R_c, "R_c", NULL));
      PyModule_AddIntConstant(module, "n_res", %(n_res)s);
      PyModule_AddObject(module, "R_vec_c_capsule", PyCapsule_New((void*)eval_res_relax, "R_vec_c", NULL));
      return module;
    }

    """

    @staticmethod
    def get_template_ulp():
        """Return the C code template for Python C extension module."""
        return """#include <Python.h>
    #include "stagesat.h"
    #include <math.h>
    #include <fenv.h>

    %(ulp_projection)s
    %(ulp_f32_projection)s

    static inline double stagesat_pow_int(double v, int p) {
      if (p == 1) return v;
      if (p == 2) return v * v;
      if (p == 3) return v * v * v;
      double res = 1.0;
      double base = v;
      int e = p;
      while (e > 0) {
        if (e & 1) res *= base;
        base *= base;
        e >>= 1;
      }
      return res;
    }

    static double R_c_impl(const double* __stagesat_x, int __stagesat_exact) {
      %(array_loads)s
      %(x_body)s
      %(rm_restore)s
      if (__stagesat_exact) {
        return %(exact_expr)s;
      }

      %(objective_computation)s
      return %(x_expr)s;
    }

    static double R_c(const double* __stagesat_x) {
      return R_c_impl(__stagesat_x, 0);
    }

    static double R_exact_c(const double* __stagesat_x) {
      return R_c_impl(__stagesat_x, 1);
    }

    static PyObject* R(PyObject* self, PyObject *args){
      %(var_declarations)s
      if (!PyArg_ParseTuple(args,"%(parse_formats)s", %(var_refs)s))
        return NULL;
      double __stagesat_arr[%(x_dim)s];
      %(pack_array)s
      return PyFloat_FromDouble(R_c(__stagesat_arr));
    }

    static PyObject* R_buf(PyObject* self, PyObject* arg) {
      Py_buffer view;
      if (PyObject_GetBuffer(arg, &view, PyBUF_CONTIG_RO) < 0)
        return NULL;
      if (view.len < (Py_ssize_t)(%(x_dim)s * sizeof(double))) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Input buffer too small");
        return NULL;
      }
      double res = R_c((const double*)view.buf);
      PyBuffer_Release(&view);
      return PyFloat_FromDouble(res);
    }

    static PyObject* R_pow_buf(PyObject* self, PyObject* args) {
      PyObject* arr;
      int p;
      if (!PyArg_ParseTuple(args, "Oi", &arr, &p))
        return NULL;
      Py_buffer view;
      if (PyObject_GetBuffer(arr, &view, PyBUF_CONTIG_RO) < 0)
        return NULL;
      if (view.len < (Py_ssize_t)(%(x_dim)s * sizeof(double))) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "Input buffer too small");
        return NULL;
      }
      const double* raw = (const double*)view.buf;
      double res;
      if (p == 1) {
        res = R_c(raw);
      } else {
        double tmp[%(x_dim)s];
        for (int k = 0; k < %(x_dim)s; ++k) {
          tmp[k] = stagesat_pow_int(raw[k], p);
        }
        res = R_c(tmp);
      }
      PyBuffer_Release(&view);
      return PyFloat_FromDouble(res);
    }

    static PyMethodDef methods[] = {
      {"R", R, METH_VARARGS, NULL},
      {"R_buf", R_buf, METH_O, NULL},
      {"R_pow_buf", R_pow_buf, METH_VARARGS, NULL},
      {NULL, NULL, 0, NULL}
    };

    static struct PyModuleDef moduledef = {
      PyModuleDef_HEAD_INIT,
      #ifdef MODULE_NAME
        MODULE_NAME,
      #else
        "foo",
      #endif
      NULL,            /* m_doc */
      -1,              /* m_size */
      methods,         /* m_methods */
      NULL,            /* m_reload */
      NULL,            /* m_traverse */
      NULL,            /* m_clear */
      NULL,            /* m_free */
    };

    PyMODINIT_FUNC
    PyInit_foo(void)
    {
      PyObject* module = PyModule_Create(&moduledef);
      if (module == NULL)
        return NULL;

      PyModule_AddIntConstant(module, "dim", %(x_dim)s);
      PyModule_AddIntConstant(module, "has_linear_proj", %(has_linear_proj)s);
      PyModule_AddObject(module, "anchors", Py_BuildValue("{%(anchor_format)s}"%(anchor_args)s));
      PyModule_AddObject(module, "R_c_capsule", PyCapsule_New((void*)R_c, "R_c", NULL));
      PyModule_AddObject(module, "R_exact_c_capsule", PyCapsule_New((void*)R_exact_c, "R_c", NULL));
      return module;
    }
    """

    @staticmethod
    def get_empty_template(const_val=0.0):
        val = f"{float(const_val):.1f}"
        template = """#include <Python.h>
    #include "stagesat.h"
    #include <math.h>
    #include <fenv.h>

    static double R_c(const double* __stagesat_x) {
      return %(const_val)s;
    }

    static void eval_res_relax(const double* __stagesat_x, double* __stagesat_out) {
    }

    static PyObject* R(PyObject* self, PyObject *args){
      return PyFloat_FromDouble(%(const_val)s);
    }

    static PyObject* R_buf(PyObject* self, PyObject* arg) {
      return PyFloat_FromDouble(%(const_val)s);
    }

    static PyObject* R_pow_buf(PyObject* self, PyObject* args) {
      return PyFloat_FromDouble(%(const_val)s);
    }

    static PyMethodDef methods[] = {
      {"R", R, METH_VARARGS, NULL},
      {"R_buf", R_buf, METH_O, NULL},
      {"R_pow_buf", R_pow_buf, METH_VARARGS, NULL},
      {NULL, NULL, 0, NULL}
    };

    static struct PyModuleDef moduledef = {
      PyModuleDef_HEAD_INIT,
      #ifdef MODULE_NAME
        MODULE_NAME,
      #else
        "foo",
      #endif
      NULL,            /* m_doc */
      -1,              /* m_size */
      methods,         /* m_methods */
      NULL,            /* m_reload */
      NULL,            /* m_traverse */
      NULL,            /* m_clear */
      NULL,            /* m_free */
    };

    PyMODINIT_FUNC
    PyInit_foo(void)
    {
      PyObject* module = PyModule_Create(&moduledef);
      if (module == NULL)
        return NULL;

      PyModule_AddIntConstant(module, "dim", 0);
      PyModule_AddIntConstant(module, "n_res", 0);
      PyModule_AddIntConstant(module, "has_linear_proj", 0);
      PyModule_AddObject(module, "anchors", Py_BuildValue("{}"));
      PyModule_AddObject(module, "R_c_capsule", PyCapsule_New((void*)R_c, "R_c", NULL));
      PyModule_AddObject(module, "R_exact_c_capsule", PyCapsule_New((void*)R_c, "R_c", NULL));
      PyModule_AddObject(module, "R_vec_c_capsule", PyCapsule_New((void*)eval_res_relax, "R_vec_c", NULL));
      return module;
    }
    """ % {"const_val": val}
        return template
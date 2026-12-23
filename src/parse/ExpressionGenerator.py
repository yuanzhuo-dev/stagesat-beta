import sympy
import z3
import collections
import warnings
import src.utils.z3_util as z3_util
import src.utils.verification as verification
from src.utils.sort import Sort

DEBUG = False


class ExpressionGenerator:
    def __init__(self):
        self.symbolTable = collections.OrderedDict()
        self.cache = set()
        self.result = []
        # Hybrid approach attributes
        self.linear_eq_constraints = []  # List of (id, lhs_expr, rhs_expr, c_var_name)
        self.linear_neq_constraints = []
        self.other_constraints = []  # List of (id, c_var_name)
        self.direct_anchors = {}  # var_name -> -0.0 for direct top-level (= var -0.0)
        self.inside_or = False
        # Linearity analysis
        self.linearity_info = {}  # Maps expr_id -> (is_linear, expr_str)
        self._current_rm = "FE_TONEAREST"
        # Continuous double-precision residual vector generation state
        self.relax_cache = set()
        self.relax_result = []
        self.residual_vars = []
        self.residual_vars_set = set()
        self.relax_inside_or = False
        self._relax_current_rm = "FE_TONEAREST"

    def reset(self):
        """Reset the generator state."""
        self.symbolTable = collections.OrderedDict()
        self.cache = set()
        self.result = []
        self.linear_eq_constraints = []
        self.linear_neq_constraints = []
        self.other_constraints = []
        self.direct_anchors = {}
        self.inside_or = False
        self.linearity_info = {}
        self._current_rm = "FE_TONEAREST"
        self.relax_cache = set()
        self.relax_result = []
        self.residual_vars = []
        self.residual_vars_set = set()
        self.relax_inside_or = False
        self._relax_current_rm = "FE_TONEAREST"

    @staticmethod
    def _has_uninterpreted_rm(expr_z3) -> bool:
        """Return True if arg(0) of an FP arithmetic node is an uninterpreted RM variable."""
        if expr_z3.num_args() < 1:
            return False
        return z3_util.is_uninterpreted_rounding_mode(expr_z3.arg(0))

    def _emit_rm(self, rm_arg, relax=False):
        c_rm = z3_util.get_rounding_mode_c_constant(rm_arg)
        if c_rm is None:
            if not relax:
                warnings.warn(
                    f"WARNING!!! rounding mode unrecognised, "
                    f"falling back to FE_TONEAREST: {rm_arg}")
            c_rm = "FE_TONEAREST"
        if relax:
            if c_rm != self._relax_current_rm:
                self.relax_result.append(f"fesetround({c_rm});")
                self._relax_current_rm = c_rm
        else:
            if c_rm != self._current_rm:
                self.result.append(f"fesetround({c_rm});")
                self._current_rm = c_rm

    def get_rounding_mode_preamble(self):
        return ""

    def get_rounding_mode_restore(self):
        """Return fesetround(FE_TONEAREST) if the active mode is not FE_TONEAREST."""
        return "fesetround(FE_TONEAREST);" if self._current_rm != "FE_TONEAREST" else ""

    def is_linear(self, expr_z3, symbolTable=None, cache=None):
        """
        Determine if an expression is linear with respect to input variables.

        Linear expressions:
        - Variables (input variables)
        - Constants
        - Addition/subtraction of linear expressions
        - Multiplication/division by constants

        Non-linear expressions:
        - Multiplication of two non-constant expressions
        - Division by a non-constant expression
        """
        if symbolTable is None:
            symbolTable = self.symbolTable
        if cache is None:
            cache = self.cache
        expr_id = expr_z3.get_id()
        if expr_id == 376:
            a = 1
        if expr_id in self.linearity_info:
            return self.linearity_info[expr_id][0]
        # Variables are linear
        if z3_util.is_variable(expr_z3):
            self.linearity_info[expr_id] = (True, "VAR")
            return True
        # Constants are linear only when finite and non-negative-zero
        if z3_util.is_value(expr_z3):
            ok = z3_util.is_finite_linear_const(expr_z3)
            self.linearity_info[expr_id] = (ok, "CONST" if ok else "SPECIAL_CONST")
            return ok
        sort_z3 = expr_z3.decl().kind()
        # Addition/Subtraction (RNE only for exact rational linear projection)
        if z3_util.is_fpAdd(expr_z3) and expr_z3.num_args() >= 3:
            if not z3_util.is_RNE(expr_z3.arg(0)):
                self.linearity_info[expr_id] = (False, "ADD_NON_RNE")
                return False
            lhs_linear = self.is_linear(expr_z3.arg(1), symbolTable, cache)
            rhs_linear = self.is_linear(expr_z3.arg(2), symbolTable, cache)
            is_linear = lhs_linear and rhs_linear
            self.linearity_info[expr_id] = (is_linear, "ADD")
            return is_linear
        if sort_z3 == z3.Z3_OP_FPA_SUB and expr_z3.num_args() >= 3:
            if not z3_util.is_RNE(expr_z3.arg(0)):
                self.linearity_info[expr_id] = (False, "SUB_NON_RNE")
                return False
            lhs_linear = self.is_linear(expr_z3.arg(1), symbolTable, cache)
            rhs_linear = self.is_linear(expr_z3.arg(2), symbolTable, cache)
            is_linear = lhs_linear and rhs_linear
            self.linearity_info[expr_id] = (is_linear, "SUB")
            return is_linear
        # Multiplication
        if z3_util.is_fpMul(expr_z3) and expr_z3.num_args() >= 3:
            if not z3_util.is_RNE(expr_z3.arg(0)):
                self.linearity_info[expr_id] = (False, "MUL_NON_RNE")
                return False
            lhs = expr_z3.arg(1)
            rhs = expr_z3.arg(2)
            lhs_is_const = z3_util.is_finite_linear_const(lhs)
            rhs_is_const = z3_util.is_finite_linear_const(rhs)
            lhs_linear = self.is_linear(lhs, symbolTable, cache)
            rhs_linear = self.is_linear(rhs, symbolTable, cache)
            is_linear = (lhs_is_const and rhs_linear) or (rhs_is_const and lhs_linear)
            self.linearity_info[expr_id] = (is_linear, f"MUL(const={lhs_is_const or rhs_is_const})")
            return is_linear
        # Division (including by constants) is routed through the general objective
        if z3_util.is_fpDiv(expr_z3):
            self.linearity_info[expr_id] = (False, "DIV")
            return False
        # Comparisons
        if sort_z3 in [z3.Z3_OP_FPA_LE, z3.Z3_OP_FPA_LT, z3.Z3_OP_FPA_GE, z3.Z3_OP_FPA_GT]:
            lhs_linear = self.is_linear(expr_z3.arg(0), symbolTable, cache)
            rhs_linear = self.is_linear(expr_z3.arg(1), symbolTable, cache)
            is_constraint_linear = lhs_linear and rhs_linear
            self.linearity_info[expr_id] = (is_constraint_linear,
                                            f"CMP_LE/LT/GE/GT(lhs={lhs_linear},rhs={rhs_linear})")
            return is_constraint_linear
        if z3_util.is_eq(expr_z3):
            lhs_linear = self.is_linear(expr_z3.arg(0), symbolTable, cache)
            rhs_linear = self.is_linear(expr_z3.arg(1), symbolTable, cache)
            is_constraint_linear = lhs_linear and rhs_linear
            self.linearity_info[expr_id] = (is_constraint_linear,
                                            f"EQ(lhs={lhs_linear},rhs={rhs_linear})")
            return is_constraint_linear
        # AND/OR operations
        if z3.is_and(expr_z3) or z3.is_or(expr_z3):
            all_linear = True
            for i in range(expr_z3.num_args()):
                arg_linear = self.is_linear(expr_z3.arg(i), symbolTable, cache)
                all_linear = all_linear and arg_linear
            op_name = "AND" if z3.is_and(expr_z3) else "OR"
            self.linearity_info[expr_id] = (all_linear, f"{op_name}(all_linear={all_linear})")
            return all_linear
        # NOT operations
        if z3.is_not(expr_z3) and expr_z3.num_args() >= 1:
            is_linear = self.is_linear(expr_z3.arg(0), symbolTable, cache)
            self.linearity_info[expr_id] = (is_linear, "NOT")
            return is_linear
        if z3_util.is_fpNeg(expr_z3):
            is_linear = self.is_linear(expr_z3.arg(0), symbolTable, cache)
            self.linearity_info[expr_id] = (is_linear, "fpNeg")
            return is_linear
        if sort_z3 == z3.Z3_OP_FPA_TO_FP:
            if (expr_z3.num_args() == 2 and z3_util.is_RNE(expr_z3.arg(0))
                    and (expr_z3.sort() == expr_z3.arg(1).sort()
                         or (expr_z3.sort() == z3.Float64() and expr_z3.arg(1).sort() == z3.Float32()))):
                is_linear = self.is_linear(expr_z3.arg(1), symbolTable, cache)
            else:
                is_linear = False
            self.linearity_info[expr_id] = (is_linear, "FPA_TO_FP")
            return is_linear
        # Default: non-linear
        self.linearity_info[expr_id] = (False, f"UNKNOWN(kind={sort_z3})")
        return False

    def print_linearity_report(self):
        """Print a summary report of linearity analysis."""
        print("\n" + "=" * 70)
        print("LINEARITY ANALYSIS REPORT")
        print("=" * 70)
        linear_constraints = []
        nonlinear_constraints = []
        operations = []
        for expr_id, (is_linear, expr_type) in self.linearity_info.items():
            if expr_type.startswith("CONSTRAINT_"):
                if is_linear:
                    linear_constraints.append((expr_id, expr_type))
                else:
                    nonlinear_constraints.append((expr_id, expr_type))
            else:
                operations.append((expr_id, is_linear, expr_type))
        print(f"\nTotal constraints analyzed: {len(linear_constraints) + len(nonlinear_constraints)}")
        print(f"  - Linear constraints: {len(linear_constraints)}")
        print(f"  - Non-linear constraints: {len(nonlinear_constraints)}")
        if linear_constraints:
            print(f"\nLinear Constraints (easier to solve):")
            for expr_id, expr_type in linear_constraints:
                print(f"  ✓ Expression ID {expr_id}: {expr_type}")
        if nonlinear_constraints:
            print(f"\nNon-Linear Constraints (harder to solve):")
            for expr_id, expr_type in nonlinear_constraints:
                print(f"  ✗ Expression ID {expr_id}: {expr_type}")
        linear_ops = [op for op in operations if op[1]]
        nonlinear_ops = [op for op in operations if not op[1]]
        if operations:
            print(f"\nIntermediate Operations:")
            print(f"  - Linear operations: {len(linear_ops)}")
            print(f"  - Non-linear operations: {len(nonlinear_ops)}")
        print("=" * 70 + "\n")

    @staticmethod
    def get_operand_type(expr, symbolTable, cache):
        """Determine if an operand is float32 or float64."""
        if z3_util.is_variable(expr):
            var_name = verification.rename_var(expr.decl().name())
            if var_name in symbolTable:
                return symbolTable[var_name]
        elif z3_util.is_value(expr):
            if expr.sort() == z3.Float32():
                return Sort.Float32
            elif expr.sort() == z3.Float64():
                return Sort.Float64
        elif expr.get_id() in cache:
            if expr.sort() == z3.Float32():
                return Sort.Float32
            elif expr.sort() == z3.Float64():
                return Sort.Float64
        return Sort.Float64

    @staticmethod
    def get_comparison_function(base_func, lhs_type, rhs_type):
        """Get the appropriate comparison function based on operand types."""
        if lhs_type == Sort.Float32 and rhs_type == Sort.Float32:
            return f"{base_func}_f32"
        else:
            return base_func

    def generate(self, expr_z3):
        """Generate C code from Z3 expression tree."""
        return self._gen_recursive(expr_z3)

    def _gen_recursive(self, expr_z3):
        """Recursively generate C code for expressions."""
        if z3_util.is_variable(expr_z3):
            return self.handle_variable(expr_z3)
        if z3_util.is_value(expr_z3):
            return self.handle_value(expr_z3)
        if expr_z3.get_id() in self.cache:
            return verification.var_name(expr_z3)
        self.cache.add(expr_z3.get_id())
        sort_z3 = expr_z3.decl().kind()
        # Handle different operation types
        handlers = {
            z3.Z3_OP_FPA_LE: self.handle_comparison,
            z3.Z3_OP_FPA_LT: self.handle_comparison,
            z3.Z3_OP_FPA_GE: self.handle_comparison,
            z3.Z3_OP_FPA_GT: self.handle_comparison,
            z3.Z3_OP_FPA_TO_FP: self.handle_cast,
            z3.Z3_OP_FPA_SUB: self.handle_arithmetic,
        }
        if sort_z3 in handlers:
            return handlers[sort_z3](expr_z3)
        if z3_util.is_eq(expr_z3):
            return self.handle_equality(expr_z3)
        if z3_util.is_fpMul(expr_z3):
            return self.handle_arithmetic(expr_z3)
        if z3_util.is_fpDiv(expr_z3):
            return self.handle_arithmetic(expr_z3)
        if z3_util.is_fpAdd(expr_z3):
            return self.handle_arithmetic(expr_z3)
        if z3.is_and(expr_z3):
            return self.handle_and(expr_z3)
        if z3.is_not(expr_z3):
            return self.handle_not(expr_z3)
        if z3_util.is_fpNeg(expr_z3):
            return self.handle_negation(expr_z3)
        if z3.is_or(expr_z3):
            return self.handle_or(expr_z3)
        raise NotImplementedError(
            f"Not implemented case for expr_z3 = {expr_z3}, kind({expr_z3.decl().kind()})")

    def handle_variable(self, expr_z3):
        """Handle variable expressions."""
        if DEBUG:
            print("-- Branch _is_variable with ", expr_z3)
        symVar = verification.rename_var(expr_z3.decl().name())
        if z3.is_int(expr_z3):
            symType = Sort.Int
        elif z3.is_fp(expr_z3):
            if expr_z3.sort() == z3.Float64():
                symType = Sort.Float64
            elif expr_z3.sort() == z3.Float32():
                symType = Sort.Float32
            else:
                raise NotImplementedError("Unexpected sort.", expr_z3.sort())
        elif z3.is_real(expr_z3):
            symType = Sort.Float
            warnings.warn(f"****WARNING****: Real variable '{symVar}' treated as floating point")
        else:
            raise NotImplementedError("Unexpected type")
        if symVar in self.symbolTable:
            assert symType == self.symbolTable[symVar]
        else:
            self.symbolTable[symVar] = symType
        return symVar

    def handle_value(self, expr_z3):
        """Handle constant value expressions."""
        if DEBUG:
            print("-- Branch _is_value")
        if z3.is_fp(expr_z3) or z3.is_real(expr_z3):
            if isinstance(expr_z3, z3.FPNumRef):
                if expr_z3.isNaN():
                    str_ret = "NAN"
                elif expr_z3.isInf() and expr_z3.decl().kind() == z3.Z3_OP_FPA_PLUS_INF:
                    str_ret = "INFINITY"
                elif expr_z3.isInf() and expr_z3.decl().kind() == z3.Z3_OP_FPA_MINUS_INF:
                    str_ret = "- INFINITY"
                elif expr_z3.isZero():
                    str_ret = "-0.0" if expr_z3.sign() else "0.0"
                else:
                    try:
                        str_ret = str(sympy.Float(str(expr_z3), 17))
                    except ValueError:
                        is_float32 = expr_z3.sort() == z3.Float32()
                        offset = 127 if is_float32 else 1023
                        exponent_raw = expr_z3.exponent_as_long()
                        if exponent_raw == 0:
                            expr_z3_exponent = -126 if is_float32 else -1022
                        else:
                            expr_z3_exponent = exponent_raw - offset
                        significand = float(str(expr_z3.significand()))
                        value = ((-1) ** float(expr_z3.sign())) * significand * (2 ** expr_z3_exponent)
                        str_ret = str(sympy.Float(value, 17))
            else:
                str_ret = str(sympy.Float(str(expr_z3), 17))
        elif z3.is_int(expr_z3):
            str_ret = str(sympy.Integer(str(expr_z3)))
        elif z3_util.is_true(expr_z3):
            str_ret = "0"
        elif z3_util.is_false(expr_z3):
            str_ret = "1"
        else:
            raise NotImplementedError("[stagesat] type not considered")
        if expr_z3.sort() == z3.Float32():
            str_ret = str_ret + "f"
        return str_ret

    def handle_comparison(self, expr_z3):
        """Handle comparison operations (LE, LT, GE, GT)."""
        lhs_expr = expr_z3.arg(0)
        rhs_expr = expr_z3.arg(1)
        sort_z3 = expr_z3.decl().kind()
        op_map = {
            z3.Z3_OP_FPA_LE: "DLE",
            z3.Z3_OP_FPA_LT: "DLT",
            z3.Z3_OP_FPA_GE: "DGE",
            z3.Z3_OP_FPA_GT: "DGT"
        }
        base_func = op_map[sort_z3]
        constraint_name = base_func[1:]  # Remove 'D' prefix
        lhs = self._gen_recursive(expr_z3.arg(0))
        rhs = self._gen_recursive(expr_z3.arg(1))
        lhs_type = self.get_operand_type(expr_z3.arg(0), self.symbolTable, self.cache)
        rhs_type = self.get_operand_type(expr_z3.arg(1), self.symbolTable, self.cache)
        lhs_linear = self.is_linear(expr_z3.arg(0), self.symbolTable, self.cache)
        rhs_linear = self.is_linear(expr_z3.arg(1), self.symbolTable, self.cache)
        is_linear = lhs_linear and rhs_linear
        expr_id = expr_z3.get_id()
        self.linearity_info[expr_id] = (
            is_linear, f"CONSTRAINT_{constraint_name}(lhs={lhs_linear},rhs={rhs_linear})")
        if is_linear and not self.inside_or:
            self.linear_neq_constraints.append((expr_id, lhs_expr, rhs_expr, verification.var_name(expr_z3)))
        func_name = self.get_comparison_function(base_func, lhs_type, rhs_type)
        comment = f" // {'LINEAR' if is_linear else 'NON-LINEAR'}"
        toAppend = f"double {verification.var_name(expr_z3)} = {func_name}({lhs},{rhs});{comment}"
        self.result.append(toAppend)
        # Track as other constraint (not linear equality)
        if not self.inside_or:
            self.other_constraints.append((expr_id, verification.var_name(expr_z3)))
        return verification.var_name(expr_z3)

    def handle_equality(self, expr_z3):
        """Handle equality operations."""
        lhs_expr = expr_z3.arg(0)
        rhs_expr = expr_z3.arg(1)
        lhs = self._gen_recursive(lhs_expr)
        rhs = self._gen_recursive(rhs_expr)
        lhs_type = self.get_operand_type(lhs_expr, self.symbolTable, self.cache)
        rhs_type = self.get_operand_type(rhs_expr, self.symbolTable, self.cache)
        lhs_linear = self.is_linear(lhs_expr, self.symbolTable, self.cache)
        rhs_linear = self.is_linear(rhs_expr, self.symbolTable, self.cache)
        is_linear = lhs_linear and rhs_linear
        expr_id = expr_z3.get_id()
        self.linearity_info[expr_id] = (
            is_linear, f"CONSTRAINT_EQ(lhs={lhs_linear},rhs={rhs_linear})")
        if is_linear and not self.inside_or:
            self.linear_eq_constraints.append((expr_id, lhs_expr, rhs_expr, verification.var_name(expr_z3)))
            comment = " // LINEAR EQ - for projection objective"
        else:
            if self.inside_or:
                comment = f" // {'LINEAR' if is_linear else 'NON-LINEAR'} EQ - inside OR (treated as other constraint)"
            else:
                self.other_constraints.append((expr_id, verification.var_name(expr_z3)))
                for v_expr, c_expr in ((lhs_expr, rhs_expr), (rhs_expr, lhs_expr)):
                    if (z3_util.is_variable(v_expr) and isinstance(c_expr, z3.FPNumRef)
                            and c_expr.isZero() and bool(c_expr.sign())):
                        self.direct_anchors[verification.rename_var(v_expr.decl().name())] = -0.0
                comment = f" // {'LINEAR' if is_linear else 'NON-LINEAR'}"
        base_eq = "DSMT_EQ" if z3_util.is_smt_eq(expr_z3) else "DEQ"
        func_name = self.get_comparison_function(base_eq, lhs_type, rhs_type)
        toAppend = f"double {verification.var_name(expr_z3)} = {func_name}({lhs},{rhs});{comment}"
        self.result.append(toAppend)
        return verification.var_name(expr_z3)

    def handle_arithmetic(self, expr_z3):
        """Handle arithmetic operations (add, sub, mul, div)."""
        sort_z3 = expr_z3.decl().kind()
        expr_type = 'float' if expr_z3.sort() == z3.FPSort(8, 24) else 'double'
        assert expr_z3.num_args() == 3
        lhs = self._gen_recursive(expr_z3.arg(1))
        rhs = self._gen_recursive(expr_z3.arg(2))
        self._emit_rm(expr_z3.arg(0))
        if z3_util.is_fpMul(expr_z3):
            op = '*'
        elif z3_util.is_fpDiv(expr_z3):
            op = '/'
        elif z3_util.is_fpAdd(expr_z3):
            op = '+'
        elif sort_z3 == z3.Z3_OP_FPA_SUB:
            op = '-'
        else:
            raise NotImplementedError("bugs in _handle_arithmetic")
        var = verification.var_name(expr_z3)
        if expr_type == 'float':
            toAppend = f"float {var} = (float)({lhs}) {op} (float)({rhs});"
        else:
            toAppend = f"double {var} = {lhs} {op} {rhs};"
        self.result.append(toAppend)
        return var

    def handle_cast(self, expr_z3):
        """Handle type casting operations."""
        assert expr_z3.num_args() == 2
        x = self._gen_recursive(expr_z3.arg(1))
        self._emit_rm(expr_z3.arg(0))
        var = verification.var_name(expr_z3)
        if expr_z3.sort() == z3.FPSort(8, 24):
            toAppend = f"float {var} = (float)({x});"
        else:
            toAppend = f"double {var} = (double)({x});"
        self.result.append(toAppend)
        return var

    def get_relax_rounding_mode_preamble(self):
        return ""

    def get_relax_rounding_mode_restore(self):
        """Return fesetround(FE_TONEAREST) for relaxed residual evaluator if needed."""
        return "fesetround(FE_TONEAREST);" if self._relax_current_rm != "FE_TONEAREST" else ""

    def generate_relaxed_residuals(self, expr_z3):
        """Generate continuous double-precision residual statements and residual variable list."""
        self.relax_cache = set()
        self.relax_result = []
        self.residual_vars = []
        self.residual_vars_set = set()
        self.relax_inside_or = False
        self._relax_current_rm = "FE_TONEAREST"
        self._gen_relax_recursive(expr_z3)
        return self.relax_result, self.residual_vars

    def _record_residual(self, var):
        if not self.relax_inside_or and var not in self.residual_vars_set:
            self.residual_vars_set.add(var)
            self.residual_vars.append(var)

    def _handle_relax_value(self, expr_z3):
        """Format constant value as double literal (without trailing 'f')."""
        val_str = self.handle_value(expr_z3)
        if expr_z3.sort() == z3.Float32() and val_str.endswith("f"):
            val_str = val_str[:-1]
        return val_str

    def _gen_relax_recursive(self, expr_z3):
        """Recursively emit double-precision relaxed residual C statements."""
        if z3_util.is_variable(expr_z3):
            return verification.rename_var(expr_z3.decl().name())
        if z3_util.is_value(expr_z3):
            return self._handle_relax_value(expr_z3)
        expr_id = expr_z3.get_id()
        var = verification.var_name(expr_z3)
        if expr_id in self.relax_cache:
            # If a cached boolean constraint is reused at top-level conjunction, ensure it is recorded
            if z3.is_bool(expr_z3) and not z3.is_and(expr_z3):
                self._record_residual(var)
            return var
        self.relax_cache.add(expr_id)
        sort_z3 = expr_z3.decl().kind()
        if sort_z3 in (z3.Z3_OP_FPA_LE, z3.Z3_OP_FPA_LT, z3.Z3_OP_FPA_GE, z3.Z3_OP_FPA_GT):
            op_map = {
                z3.Z3_OP_FPA_LE: "r_DLE",
                z3.Z3_OP_FPA_LT: "r_DLT",
                z3.Z3_OP_FPA_GE: "r_DGE",
                z3.Z3_OP_FPA_GT: "r_DGT",
            }
            lhs = self._gen_relax_recursive(expr_z3.arg(0))
            rhs = self._gen_relax_recursive(expr_z3.arg(1))
            self.relax_result.append(f"double {var} = {op_map[sort_z3]}({lhs},{rhs});")
            self._record_residual(var)
            return var
        if z3_util.is_eq(expr_z3):
            lhs = self._gen_relax_recursive(expr_z3.arg(0))
            rhs = self._gen_relax_recursive(expr_z3.arg(1))
            self.relax_result.append(f"double {var} = r_DEQ({lhs},{rhs});")
            self._record_residual(var)
            return var
        if sort_z3 == z3.Z3_OP_FPA_TO_FP:
            x = self._gen_relax_recursive(expr_z3.arg(1))
            self._emit_rm(expr_z3.arg(0), relax=True)
            self.relax_result.append(f"double {var} = (double)({x});")
            return var
        if (sort_z3 == z3.Z3_OP_FPA_SUB or z3_util.is_fpMul(expr_z3)
                or z3_util.is_fpDiv(expr_z3) or z3_util.is_fpAdd(expr_z3)):
            lhs = self._gen_relax_recursive(expr_z3.arg(1))
            rhs = self._gen_relax_recursive(expr_z3.arg(2))
            self._emit_rm(expr_z3.arg(0), relax=True)
            if z3_util.is_fpMul(expr_z3):
                op = '*'
            elif z3_util.is_fpDiv(expr_z3):
                op = '/'
            elif z3_util.is_fpAdd(expr_z3):
                op = '+'
            else:
                op = '-'
            self.relax_result.append(f"double {var} = {lhs} {op} {rhs};")
            return var
        if z3_util.is_fpNeg(expr_z3):
            op1 = self._gen_relax_recursive(expr_z3.arg(0))
            self.relax_result.append(f"double {var} = -({op1});")
            return var
        if z3.is_and(expr_z3):
            if not self.relax_inside_or:
                # Top-level conjunction: each child contributes directly to residual_vars
                for i in range(expr_z3.num_args()):
                    self._gen_relax_recursive(expr_z3.arg(i))
                return var
            # Nested AND inside OR: combine via r_BAND (hypot)
            first_arg = self._gen_relax_recursive(expr_z3.arg(0))
            self.relax_result.append(f"double {var} = {first_arg};")
            for i in range(1, expr_z3.num_args()):
                arg_i = self._gen_relax_recursive(expr_z3.arg(i))
                self.relax_result.append(f"{var} = r_BAND({var},{arg_i});")
            return var
        if z3.is_or(expr_z3):
            old_inside_or = self.relax_inside_or
            self.relax_inside_or = True
            first_arg = self._gen_relax_recursive(expr_z3.arg(0))
            self.relax_result.append(f"double {var} = {first_arg};")
            for i in range(1, expr_z3.num_args()):
                arg_i = self._gen_relax_recursive(expr_z3.arg(i))
                self.relax_result.append(f"{var} = r_BOR({var},{arg_i});")
            self.relax_inside_or = old_inside_or
            self._record_residual(var)
            return var
        if z3.is_not(expr_z3):
            inner = expr_z3.arg(0)
            if z3.is_or(inner):
                new_expr = z3.And(*[z3.Not(inner.arg(i)) for i in range(inner.num_args())])
                result_var = self._gen_relax_recursive(new_expr)
                if self.relax_inside_or:
                    self.relax_result.append(f"double {var} = {result_var};")
                return var
            if z3.is_and(inner):
                new_expr = z3.Or(*[z3.Not(inner.arg(i)) for i in range(inner.num_args())])
                result_var = self._gen_relax_recursive(new_expr)
                if self.relax_inside_or:
                    self.relax_result.append(f"double {var} = {result_var};")
                return var
            if z3.is_not(inner):
                result_var = self._gen_relax_recursive(inner.arg(0))
                if self.relax_inside_or:
                    self.relax_result.append(f"double {var} = {result_var};")
                return var
            op1 = self._gen_relax_recursive(inner.arg(0))
            op2 = self._gen_relax_recursive(inner.arg(1))
            comparison_map = {
                'is_ge': 'r_DLT',
                'is_gt': 'r_DLE',
                'is_le': 'r_DGT',
                'is_lt': 'r_DGE',
                'is_eq': 'r_DNE',
                'is_distinct': 'r_DEQ',
            }
            for check_name, func_name in comparison_map.items():
                if getattr(z3_util, check_name)(inner):
                    self.relax_result.append(f"double {var} = {func_name}({op1},{op2});")
                    self._record_residual(var)
                    return var
            raise NotImplementedError(
                f"Not implemented case in relaxed NOT handler for inner expr kind: {inner.decl().kind()}")
        raise NotImplementedError(
            f"Not implemented case in relaxed residual generator for expr_z3 = {expr_z3}, kind({sort_z3})")

    def handle_and(self, expr_z3):
        """Handle AND operations."""
        if DEBUG:
            print("-- Branch _is_and")
        var = verification.var_name(expr_z3)
        first_arg = self._gen_recursive(expr_z3.arg(0))
        if expr_z3.num_args() == 1:
            self.result.append(f"double {var} = {first_arg};")
            return var
        self.result.append(f"double {var} = {first_arg};")
        for i in range(1, expr_z3.num_args()):
            arg_i = self._gen_recursive(expr_z3.arg(i))
            self.result.append(f"{var} = BAND({var},{arg_i});")
        return var

    def handle_or(self, expr_z3):
        """Handle OR operations."""
        if DEBUG:
            print("-- Branch _is_or")
        old_inside_or = self.inside_or
        self.inside_or = True
        var = verification.var_name(expr_z3)
        first_arg = self._gen_recursive(expr_z3.arg(0))
        self.result.append(f"double {var} = {first_arg};")
        for i in range(1, expr_z3.num_args()):
            arg_i = self._gen_recursive(expr_z3.arg(i))
            self.result.append(f"{var} = BOR({var},{arg_i});")
        self.inside_or = old_inside_or
        # add outermost BOR result as one other_constraints entry
        if not old_inside_or:
            self.other_constraints.append((expr_z3.get_id(), var))
        return var

    def handle_not(self, expr_z3):
        """Handle NOT operations."""
        assert expr_z3.num_args() == 1
        inner = expr_z3.arg(0)
        # De Morgan: not(a or b) = and(not a, not b)
        if z3.is_or(inner):
            new_expr = z3.And(*[z3.Not(inner.arg(i)) for i in range(inner.num_args())])
            result_var = self._gen_recursive(new_expr)
            toAppend = f"double {verification.var_name(expr_z3)} = {result_var};"
            self.result.append(toAppend)
            return verification.var_name(expr_z3)
        # De Morgan: not(a and b) = or(not a, not b)
        if z3.is_and(inner):
            new_expr = z3.Or(*[z3.Not(inner.arg(i)) for i in range(inner.num_args())])
            result_var = self._gen_recursive(new_expr)
            toAppend = f"double {verification.var_name(expr_z3)} = {result_var};"
            self.result.append(toAppend)
            return verification.var_name(expr_z3)
        # double negation  not(not(expr)) → reuse expr's distance value ──
        if z3.is_not(inner):
            result_var = self._gen_recursive(inner.arg(0))
            toAppend = f"double {verification.var_name(expr_z3)} = {result_var};"
            self.result.append(toAppend)
            return verification.var_name(expr_z3)
        if inner.num_args() != 2:
            warnings.warn(f"WARNING!!! arg(0) num_args != 2: {inner}")
        op1 = self._gen_recursive(inner.arg(0))
        op2 = self._gen_recursive(inner.arg(1))
        lhs_type = self.get_operand_type(inner.arg(0), self.symbolTable, self.cache)
        rhs_type = self.get_operand_type(inner.arg(1), self.symbolTable, self.cache)
        lhs_linear = self.is_linear(inner.arg(0), self.symbolTable, self.cache)
        rhs_linear = self.is_linear(inner.arg(1), self.symbolTable, self.cache)
        is_linear = lhs_linear and rhs_linear
        expr_id = expr_z3.get_id()
        comparison_map = {
            'is_ge': ('DLT', 'CONSTRAINT_NOT_GE'),
            'is_gt': ('DLE', 'CONSTRAINT_NOT_GT'),
            'is_le': ('DGT', 'CONSTRAINT_NOT_LE'),
            'is_lt': ('DGE', 'CONSTRAINT_NOT_LT'),
            'is_smt_eq': ('DSMT_NE', 'CONSTRAINT_NOT_SMT_EQ'),
            'is_fp_eq': ('DNE', 'CONSTRAINT_NOT_EQ'),
            'is_distinct': ('DSMT_EQ', 'CONSTRAINT_NOT_DISTINCT')
        }
        for check_name, (func_base, constraint_type) in comparison_map.items():
            check_func = getattr(z3_util, check_name)
            if check_func(inner):
                func = self.get_comparison_function(func_base, lhs_type, rhs_type)
                self.linearity_info[expr_id] = (
                    is_linear, f"{constraint_type}(lhs={lhs_linear},rhs={rhs_linear})")
                break
        else:
            raise NotImplementedError(
                f"Not implemented case in NOT handler for inner expr kind: {inner.decl().kind()}")
        if not self.inside_or:
            self.other_constraints.append((expr_id, verification.var_name(expr_z3)))
        comment = f" // {'LINEAR' if is_linear else 'NON-LINEAR'}"
        toAppend = f"double {verification.var_name(expr_z3)} = {func}({op1},{op2});{comment}"
        self.result.append(toAppend)
        return verification.var_name(expr_z3)

    def handle_negation(self, expr_z3):
        """Handle negation operations."""
        assert expr_z3.num_args() == 1
        op1 = self._gen_recursive(expr_z3.arg(0))
        expr_type = 'float' if expr_z3.sort() == z3.FPSort(8, 24) else 'double'
        toAppend = f"{expr_type} {verification.var_name(expr_z3)} = - {op1} ;"
        self.result.append(toAppend)
        return verification.var_name(expr_z3)
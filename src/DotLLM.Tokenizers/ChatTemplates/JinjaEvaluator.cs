using System.Collections;
using System.Text;

namespace DotLLM.Tokenizers.ChatTemplates;

/// <summary>
/// Runtime value produced by evaluating a <see cref="MacroNode"/> and stored as a regular
/// scope variable under the macro's name — so a later <c>{{ name(args) }}</c> resolves through
/// the same identifier lookup as any other variable, and macros defined inside a loop or
/// conditional are only callable once that branch actually executes (matches Jinja2).
/// </summary>
internal sealed record JinjaMacroValue(
    IReadOnlyList<(string Name, IExpression? Default)> Parameters,
    IReadOnlyList<ITemplateNode> Body);

/// <summary>
/// Tree-walking evaluator: executes a JinjaTemplate AST against a variable context
/// and produces the rendered output string.
/// </summary>
internal sealed class JinjaEvaluator
{
    /// <summary>Sentinel value representing an undefined variable (distinct from null).</summary>
    internal static readonly object Undefined = new();

    private readonly List<Dictionary<string, object?>> _scopes = new();
    private readonly StringBuilder _output = new();

    private static readonly Dictionary<string, Func<object?, IReadOnlyList<object?>, object?>> Filters = new()
    {
        ["trim"] = (input, _) => input?.ToString()?.Trim() ?? "",
        ["tojson"] = (input, args) => ToJson(input, args.Count > 0 ? ToInt(args[0]) : 0),
        ["length"] = (input, _) => GetLength(input),
        // jinja2 `default(value='', boolean=False)`: undefined (and None) take the default; with boolean=True every falsy value does too
        // (Mistral 5 Nano: `reasoning_effort | default('high', true)` maps "" to "high", #2466).
        ["default"] = (input, args) =>
        {
            if (input is null || ReferenceEquals(input, Undefined) || (args.Count > 1 && IsTruthy(args[1]) && !IsTruthy(input)))
                return args.Count > 0 ? args[0] : "";
            return input;
        },
        ["upper"] = (input, _) => input?.ToString()?.ToUpperInvariant() ?? "",
        ["lower"] = (input, _) => input?.ToString()?.ToLowerInvariant() ?? "",
        ["first"] = (input, _) => GetFirst(input),
        ["last"] = (input, _) => GetLast(input),
        ["string"] = (input, _) => Stringify(input),
        // Jinja `float`: numbers widen; a string parses (invariant) or falls back to 0.0 like jinja2's default; anything else is 0.0.
        ["float"] = (input, args) => input switch
        {
            double d => d,
            int i => (double)i,
            long l => (double)l,
            string str when double.TryParse(str.Trim(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v) => v,
            _ => args.Count > 0 && args[0] is double dd ? dd : 0.0,
        },
        ["list"] = (input, _) => input is IList list ? list : input is IEnumerable e ? ToList(e) : new List<object?> { input },
        ["items"] = (input, _) => GetDictItems(input),
        ["dictsort"] = (input, _) => DictSort(input),
        ["join"] = (input, args) => JoinFilter(input, args),
        ["replace"] = (input, args) => ReplaceFilter(input, args),
        ["selectattr"] = (input, args) => SelectAttrFilter(input, args),
        ["map"] = (input, args) => MapFilter(input, args),
        // unique(case_sensitive=false): first occurrences in order; strings compare case-insensitively unless case_sensitive (Muse Glimmer's recipient list, #2405).
        ["unique"] = (input, args) => UniqueFilter(input, args.Count > 0 && IsTruthy(args[0])),
        ["safe"] = (input, _) => input, // no-op: marks string as HTML-safe (irrelevant for LLM templates)
    };

    public JinjaEvaluator(Dictionary<string, object?> context)
    {
        _scopes.Add(context);
    }

    public string Evaluate(JinjaTemplate template)
    {
        _output.Clear();
        foreach (var node in template.Nodes)
            EvaluateNode(node);
        return _output.ToString();
    }

    // ── Node evaluation ──

    private void EvaluateNode(ITemplateNode node)
    {
        switch (node)
        {
            case TextNode text:
                _output.Append(text.Text);
                break;

            case ExpressionOutputNode exprOut:
                var value = EvalExpr(exprOut.Expression);
                _output.Append(Stringify(value));
                break;

            case ForNode forNode:
                EvaluateFor(forNode);
                break;

            case IfNode ifNode:
                EvaluateIf(ifNode);
                break;

            case SetNode setNode:
                SetVariable(setNode.Name, EvalExpr(setNode.Value));
                break;

            case SetBlockNode setBlock:
                SetVariable(setBlock.Name, RenderNodes(setBlock.Body));
                break;

            case SetAttributeNode setAttr:
                EvaluateSetAttribute(setAttr);
                break;

            case MacroNode macroNode:
                // Registered as a plain scope variable (see JinjaMacroValue) so calls resolve
                // through the same LookupVariable path as any other identifier.
                SetVariable(macroNode.Name, new JinjaMacroValue(macroNode.Parameters, macroNode.Body));
                break;
        }
    }

    /// <summary>Binds the loop variable(s) for one item, unpacking dict entries / 2-element lists when the loop has two variables.</summary>
    private void BindLoopVariables(ForNode node, object? item)
    {
        if (node.SecondVariableName != null && item is KeyValuePair<string, object?> kvp)
        {
            SetVariable(node.VariableName, kvp.Key);
            SetVariable(node.SecondVariableName, kvp.Value);
        }
        else if (node.SecondVariableName != null && item is IList tupleList && tupleList.Count >= 2)
        {
            SetVariable(node.VariableName, tupleList[0]);
            SetVariable(node.SecondVariableName, tupleList[1]);
        }
        else
        {
            SetVariable(node.VariableName, item);
        }
    }

    private void EvaluateFor(ForNode node)
    {
        var iterableValue = EvalExpr(node.Iterable);
        // Jinja iterates a dict's KEYS when the loop has a single variable (two variables unpack items()).
        var items = iterableValue is Dictionary<string, object?> keyedDict && node.SecondVariableName is null
            ? keyedDict.Keys.Cast<object?>()
            : ToEnumerable(iterableValue);
        var itemList = items.ToList();

        if (node.Filter is not null)
        {
            // Evaluate the per-item filter in a scope that binds the loop variable(s) exactly as the body will see them.
            var kept = new List<object?>(itemList.Count);
            foreach (var candidate in itemList)
            {
                PushScope();
                BindLoopVariables(node, candidate);
                bool keep = IsTruthy(EvalExpr(node.Filter));
                PopScope();
                if (keep) kept.Add(candidate);
            }
            itemList = kept;
        }

        if (itemList.Count == 0)
        {
            if (node.ElseBody != null)
                foreach (var n in node.ElseBody)
                    EvaluateNode(n);
            return;
        }

        int length = itemList.Count;
        for (int i = 0; i < length; i++)
        {
            PushScope();

            var item = itemList[i];

            BindLoopVariables(node, item);

            // Set loop variable. previtem/nextitem are intentionally omitted rather than set to
            // Undefined at the first/last iteration respectively — member access on a
            // Dictionary<string, object?> already yields Undefined for an absent key (see
            // EvalMemberAccess), so this reuses the evaluator's existing undefined convention
            // instead of inventing a new one, and never throws at the boundary (Jinja2 semantics).
            var loopVar = new Dictionary<string, object?>
            {
                ["index"] = i + 1,
                ["index0"] = i,
                ["first"] = i == 0,
                ["last"] = i == length - 1,
                ["length"] = length,
                ["revindex"] = length - i,
                ["revindex0"] = length - i - 1,
            };
            if (i > 0)
                loopVar["previtem"] = itemList[i - 1];
            if (i < length - 1)
                loopVar["nextitem"] = itemList[i + 1];
            SetVariable("loop", loopVar);

            foreach (var bodyNode in node.Body)
                EvaluateNode(bodyNode);

            PopScope();
        }
    }

    private void EvaluateIf(IfNode node)
    {
        foreach (var (condition, body) in node.Branches)
        {
            if (IsTruthy(EvalExpr(condition)))
            {
                foreach (var n in body)
                    EvaluateNode(n);
                return;
            }
        }

        if (node.ElseBody != null)
            foreach (var n in node.ElseBody)
                EvaluateNode(n);
    }

    private void EvaluateSetAttribute(SetAttributeNode node)
    {
        var obj = LookupVariable(node.ObjectName);
        if (obj is Dictionary<string, object?> dict)
        {
            dict[node.AttributeName] = EvalExpr(node.Value);
        }
        else
        {
            throw new JinjaException($"Cannot set attribute on non-object: {node.ObjectName}");
        }
    }

    // ── Expression evaluation ──

    private object? EvalExpr(IExpression expr)
    {
        switch (expr)
        {
            case LiteralExpr lit:
                return lit.Value;

            case IdentifierExpr ident:
                return LookupVariable(ident.Name);

            case MemberAccessExpr member:
                return EvalMemberAccess(member);

            case IndexAccessExpr index:
                return EvalIndexAccess(index);

            case BinaryExpr binary:
                return EvalBinary(binary);

            case UnaryExpr unary:
                return EvalUnary(unary);

            case FilterExpr filter:
                return EvalFilter(filter);

            case ConditionalExpr cond:
                return IsTruthy(EvalExpr(cond.Condition))
                    ? EvalExpr(cond.TrueValue)
                    : EvalExpr(cond.FalseValue);

            case FunctionCallExpr func:
                return EvalFunctionCall(func);

            case MethodCallExpr method:
                return EvalMethodCall(method);

            case IsDefinedExpr isDef:
                return EvalIsDefined(isDef);

            case IsTestExpr isTest:
                return EvalIsTest(isTest);

            case ListExpr list:
                return list.Items.Select(EvalExpr).ToList();

            case DictExpr dict:
                var result = new Dictionary<string, object?>();
                foreach (var (key, value) in dict.Pairs)
                    result[Stringify(EvalExpr(key))] = EvalExpr(value);
                return result;

            case SliceExpr slice:
                return EvalSlice(slice);

            default:
                throw new JinjaException($"Unknown expression type: {expr.GetType().Name}");
        }
    }

    private object? EvalMemberAccess(MemberAccessExpr expr)
    {
        var obj = EvalExpr(expr.Object);

        if (obj is Dictionary<string, object?> dict)
        {
            if (dict.TryGetValue(expr.Member, out var val))
                return val;
            return Undefined;
        }

        if (obj is null || ReferenceEquals(obj, Undefined))
            return Undefined;

        // Handle string properties
        if (obj is string s && expr.Member == "length")
            return s.Length;

        // Handle list properties
        if (obj is IList list && expr.Member == "length")
            return list.Count;

        return Undefined;
    }

    private object? EvalIndexAccess(IndexAccessExpr expr)
    {
        var obj = EvalExpr(expr.Object);
        var index = EvalExpr(expr.Index);

        if (obj is IList list && index is int i)
        {
            if (i < 0) i += list.Count; // Python-style negative indexing
            return i >= 0 && i < list.Count ? list[i] : Undefined;
        }

        if (obj is Dictionary<string, object?> dict && index is string key)
        {
            return dict.TryGetValue(key, out var val) ? val : Undefined;
        }

        if (obj is string s && index is int idx)
        {
            if (idx < 0) idx += s.Length;
            return idx >= 0 && idx < s.Length ? s[idx].ToString() : Undefined;
        }

        return Undefined;
    }

    private object? EvalBinary(BinaryExpr expr)
    {
        // Short-circuit for And/Or
        if (expr.Op == BinaryOp.And)
        {
            var left = EvalExpr(expr.Left);
            return !IsTruthy(left) ? left : EvalExpr(expr.Right);
        }

        if (expr.Op == BinaryOp.Or)
        {
            var left = EvalExpr(expr.Left);
            return IsTruthy(left) ? left : EvalExpr(expr.Right);
        }

        var lhs = EvalExpr(expr.Left);
        var rhs = EvalExpr(expr.Right);

        return expr.Op switch
        {
            BinaryOp.Add => Add(lhs, rhs),
            BinaryOp.Subtract => Subtract(lhs, rhs),
            BinaryOp.Multiply => Multiply(lhs, rhs),
            BinaryOp.Divide => Divide(lhs, rhs),
            BinaryOp.Modulo => Modulo(lhs, rhs),
            BinaryOp.Concat => Stringify(lhs) + Stringify(rhs),
            BinaryOp.Eq => Equals(lhs, rhs),
            BinaryOp.Ne => !Equals(lhs, rhs),
            BinaryOp.Lt => Compare(lhs, rhs) < 0,
            BinaryOp.Gt => Compare(lhs, rhs) > 0,
            BinaryOp.Le => Compare(lhs, rhs) <= 0,
            BinaryOp.Ge => Compare(lhs, rhs) >= 0,
            BinaryOp.In => Contains(rhs, lhs),
            _ => throw new JinjaException($"Unknown binary operator: {expr.Op}")
        };
    }

    private object? EvalUnary(UnaryExpr expr)
    {
        var operand = EvalExpr(expr.Operand);
        return expr.Op switch
        {
            UnaryOp.Not => !IsTruthy(operand),
            // Box each arm separately: `cond ? -i : cond2 ? -d : throw` is typed double, which turned -1 into -1.0 and broke
            // negative list/string indexing (`x[-1]`).
            UnaryOp.Negate => operand switch
            {
                int i => (object)(-i),
                long l => -l,
                double d => -d,
                _ => throw new JinjaException("Cannot negate non-number"),
            },
            _ => throw new JinjaException($"Unknown unary operator: {expr.Op}")
        };
    }

    /// <summary>An evaluated <c>name=value</c> filter argument.</summary>
    private sealed record FilterKwArg(string Name, object? Value);

    private object? EvalFilter(FilterExpr expr)
    {
        var input = EvalExpr(expr.Input);
        var raw = expr.Args.Select(a => a is KwArgExpr kw ? new FilterKwArg(kw.Name, EvalExpr(kw.Value)) : EvalExpr(a)).ToList();

        // sort(reverse=false, case_sensitive=false, attribute=None): Qwen4-35B-A3B's template orders tool results with `| sort(attribute='position')` (#2229).
        if (expr.FilterName == "sort")
        {
            var kw = raw.OfType<FilterKwArg>().ToDictionary(k => k.Name, k => k.Value);
            var pos = raw.Where(a => a is not FilterKwArg).ToList();
            object? Arg(string name, int index) => kw.TryGetValue(name, out var v) ? v : index < pos.Count ? pos[index] : null;
            return SortFilter(input, IsTruthy(Arg("reverse", 0)), IsTruthy(Arg("case_sensitive", 1)), Arg("attribute", 2));
        }

        // tojson / dictsort read keyword arguments (HF's `tojson(sort_keys=true, separators=(",", ":"))`, `dictsort(case_sensitive=true)`).
        if (raw.Any(a => a is FilterKwArg))
        {
            var kwargs = raw.OfType<FilterKwArg>().ToDictionary(k => k.Name, k => k.Value);
            var positional = raw.Where(a => a is not FilterKwArg).ToList();
            if (expr.FilterName == "tojson")
                return ToJsonWithOptions(input, kwargs, positional);
            if (expr.FilterName == "dictsort")
                return DictSort(input, kwargs.TryGetValue("case_sensitive", out var cs) && IsTruthy(cs));
        }

        // Any other filter keeps the historical behaviour: keyword names are ignored and values are positional.
        var args = raw.Select(a => a is FilterKwArg k ? k.Value : a).ToList();

        if (Filters.TryGetValue(expr.FilterName, out var filter))
            return filter(input, args);

        throw new JinjaException($"Unknown filter: {expr.FilterName}");
    }

    /// <summary>Jinja's <c>sort</c>: a stable ordering of an iterable, optionally by a (dotted) attribute / dict key; strings compare case-insensitively unless <paramref name="caseSensitive"/>.</summary>
    private object? SortFilter(object? input, bool reverse, bool caseSensitive, object? attribute)
    {
        if (input is not System.Collections.IEnumerable seq || input is string) throw new JinjaException("sort expects a list");
        object? Key(object? item)
        {
            if (attribute is not null)
                foreach (string part in Stringify(attribute).Split('.'))
                    item = item is Dictionary<string, object?> d && d.TryGetValue(part, out var v) ? v : Undefined;
            return !caseSensitive && item is string str ? str.ToLowerInvariant() : item;
        }
        var items = seq.Cast<object?>().Select((v, i) => (Value: v, Key: Key(v), Index: i)).ToList();
        items.Sort((a, b) =>
        {
            int c = Compare(a.Key, b.Key);
            if (reverse) c = -c;
            return c != 0 ? c : a.Index.CompareTo(b.Index);   // List.Sort is unstable: break ties by the original position
        });
        return items.Select(t => t.Value).ToList();
    }

    private object? EvalFunctionCall(FunctionCallExpr expr)
    {
        switch (expr.Name)
        {
            case "raise_exception":
            {
                var msg = expr.Args.Count > 0 ? Stringify(EvalExpr(expr.Args[0].Value)) : "Template error";
                throw new JinjaException(msg);
            }

            case "namespace":
            {
                var ns = new Dictionary<string, object?>();
                foreach (var (name, value) in expr.Args)
                {
                    if (name != null)
                        ns[name] = EvalExpr(value);
                }
                return ns;
            }

            case "range":
            {
                var args = expr.Args.Select(a => EvalExpr(a.Value)).ToList();
                return args.Count switch
                {
                    1 => Enumerable.Range(0, ToInt(args[0])).Cast<object?>().ToList(),
                    2 => Enumerable.Range(ToInt(args[0]), Math.Max(0, ToInt(args[1]) - ToInt(args[0]))).Cast<object?>().ToList(),
                    3 => RangeWithStep(ToInt(args[0]), ToInt(args[1]), ToInt(args[2])),
                    _ => throw new JinjaException("range() takes 1 to 3 arguments")
                };
            }

            case "dict":
            {
                var dict = new Dictionary<string, object?>();
                foreach (var (name, value) in expr.Args)
                {
                    if (name != null)
                        dict[name] = EvalExpr(value);
                }
                return dict;
            }

            case "cycler":
            {
                // Simple cycler implementation - return first arg for now
                return expr.Args.Count > 0 ? EvalExpr(expr.Args[0].Value) : null;
            }

            case "strftime_now":
            {
                var format = expr.Args.Count > 0 ? Stringify(EvalExpr(expr.Args[0].Value)) : "%Y-%m-%d";
                return FormatStrftime(DateTime.UtcNow, format);
            }

            default:
            {
                // Check if it's a variable that's callable (e.g., user-provided function)
                var func = LookupVariable(expr.Name);
                if (func is JinjaMacroValue macro)
                    return CallMacro(macro, expr.Args);
                if (func is Func<object?[], object?> callable)
                {
                    var args = expr.Args.Select(a => EvalExpr(a.Value)).ToArray();
                    return callable(args);
                }
                throw new JinjaException($"Unknown function: {expr.Name}");
            }
        }
    }

    /// <summary>
    /// Invokes a macro call site: binds positional/keyword arguments to the macro's declared
    /// parameters (falling back to each parameter's default expression, then
    /// <see cref="Undefined"/>), then renders the macro body in its own pushed scope. Named args
    /// take priority over positional position — mirrors Jinja2/Python keyword-argument binding.
    /// </summary>
    private object? CallMacro(JinjaMacroValue macro, IReadOnlyList<(string? Name, IExpression Value)> callArgs)
    {
        PushScope();
        try
        {
            var positional = new List<object?>();
            var named = new Dictionary<string, object?>();
            foreach (var (name, valueExpr) in callArgs)
            {
                var value = EvalExpr(valueExpr);
                if (name is not null)
                    named[name] = value;
                else
                    positional.Add(value);
            }

            for (int i = 0; i < macro.Parameters.Count; i++)
            {
                var (paramName, defaultExpr) = macro.Parameters[i];
                object? value;
                if (named.TryGetValue(paramName, out var namedVal))
                    value = namedVal;
                else if (i < positional.Count)
                    value = positional[i];
                else if (defaultExpr is not null)
                    value = EvalExpr(defaultExpr);
                else
                    value = Undefined;
                SetVariable(paramName, value);
            }

            return RenderNodes(macro.Body);
        }
        finally
        {
            PopScope();
        }
    }

    /// <summary>
    /// Renders a node list into its own returned string by temporarily redirecting
    /// <see cref="_output"/> — used for macro bodies, whose rendered text is captured as the
    /// expression's return value at the call site rather than appended straight to the
    /// top-level template output. Restores the caller's in-progress output afterward, so nested
    /// macro calls (a macro invoking another macro) compose correctly via normal recursion.
    /// </summary>
    private string RenderNodes(IReadOnlyList<ITemplateNode> nodes)
    {
        var saved = _output.ToString();
        _output.Clear();
        foreach (var node in nodes)
            EvaluateNode(node);
        var rendered = _output.ToString();
        _output.Clear();
        _output.Append(saved);
        return rendered;
    }

    private object? EvalMethodCall(MethodCallExpr expr)
    {
        var obj = EvalExpr(expr.Object);
        var args = expr.Args.Select(EvalExpr).ToList();

        if (obj is string s)
        {
            return expr.MethodName switch
            {
                "strip" => PyStrip(s, args, true, true),
                "lstrip" => PyStrip(s, args, true, false),
                "rstrip" => PyStrip(s, args, false, true),
                "upper" => s.ToUpperInvariant(),
                "lower" => s.ToLowerInvariant(),
                "startswith" => args.Count > 0 && s.StartsWith(Stringify(args[0]), StringComparison.Ordinal),
                "endswith" => args.Count > 0 && s.EndsWith(Stringify(args[0]), StringComparison.Ordinal),
                "replace" => args.Count >= 2 ? s.Replace(Stringify(args[0]), Stringify(args[1])) : s,
                "split" => args.Count > 0
                    ? s.Split(Stringify(args[0])).Cast<object?>().ToList()
                    : s.Split().Cast<object?>().ToList(),
                "join" => s, // string.join doesn't make sense — pass through
                _ => throw new JinjaException($"Unknown string method: {expr.MethodName}")
            };
        }

        if (obj is IList list)
        {
            return expr.MethodName switch
            {
                "append" => AppendToList(list, args),
                "insert" => InsertIntoList(list, args),
                _ => throw new JinjaException($"Unknown list method: {expr.MethodName}")
            };
        }

        if (obj is Dictionary<string, object?> dict)
        {
            return expr.MethodName switch
            {
                "items" => dict.Select(kvp => (object?)new List<object?> { kvp.Key, kvp.Value }).ToList(),
                "keys" => dict.Keys.Cast<object?>().ToList(),
                "values" => dict.Values.ToList(),
                "get" => args.Count >= 1 && dict.TryGetValue(Stringify(args[0]), out var val) ? val :
                          args.Count >= 2 ? args[1] : null,
                "update" => UpdateDict(dict, args),
                _ => throw new JinjaException($"Unknown dict method: {expr.MethodName}")
            };
        }

        // Fallback: coerce to string for string-like methods
        if (obj is not null && expr.MethodName is "strip" or "lstrip" or "rstrip"
                or "upper" or "lower" or "startswith" or "endswith" or "replace" or "split")
        {
            var str = Stringify(obj);
            return expr.MethodName switch
            {
                "strip" => PyStrip(str, args, true, true),
                "lstrip" => PyStrip(str, args, true, false),
                "rstrip" => PyStrip(str, args, false, true),
                "upper" => str.ToUpperInvariant(),
                "lower" => str.ToLowerInvariant(),
                "startswith" => args.Count > 0 && str.StartsWith(Stringify(args[0]), StringComparison.Ordinal),
                "endswith" => args.Count > 0 && str.EndsWith(Stringify(args[0]), StringComparison.Ordinal),
                "replace" => args.Count >= 2 ? str.Replace(Stringify(args[0]), Stringify(args[1])) : str,
                "split" => args.Count > 0
                    ? str.Split(Stringify(args[0])).Cast<object?>().ToList()
                    : (object)str.Split().Cast<object?>().ToList(),
                _ => str,
            };
        }

        throw new JinjaException($"Cannot call method '{expr.MethodName}' on {obj?.GetType().Name ?? "null"}");
    }

    private object? EvalIsDefined(IsDefinedExpr expr)
    {
        // Evaluate target but track if it resolves to Undefined
        var value = EvalExpr(expr.Target);
        bool defined = !ReferenceEquals(value, Undefined);
        return expr.Negated ? !defined : defined;
    }

    private static List<object?> UniqueFilter(object? input, bool caseSensitive)
    {
        var seen = new HashSet<object?>(caseSensitive ? EqualityComparer<object?>.Default : new CaseFoldComparer());
        var result = new List<object?>();
        if (input is IEnumerable e and not string)
            foreach (var item in e)
                if (seen.Add(item)) result.Add(item);
        return result;
    }

    private sealed class CaseFoldComparer : IEqualityComparer<object?>
    {
        bool IEqualityComparer<object?>.Equals(object? x, object? y)
            => x is string a && y is string b ? string.Equals(a, b, StringComparison.OrdinalIgnoreCase) : object.Equals(x, y);
        public int GetHashCode(object? o) => o is string s ? StringComparer.OrdinalIgnoreCase.GetHashCode(s) : o?.GetHashCode() ?? 0;
    }

    private static bool SameAs(object? a, object? b)
        => a is null ? b is null
         : a is bool x ? b is bool y && x == y
         : ReferenceEquals(a, b);

    private object? EvalIsTest(IsTestExpr expr)
    {
        var value = EvalExpr(expr.Target);
        bool result = expr.TestName switch
        {
            "none" => value is null,
            // "is defined" is parsed separately as IsDefinedExpr (see JinjaParser), but "is
            // undefined" falls through to the generic identifier-test path here — mirror the
            // same Undefined-sentinel check so both spellings agree.
            "undefined" => ReferenceEquals(value, Undefined),
            "mapping" => value is Dictionary<string, object?>,
            "string" => value is string,
            "sequence" => value is IList,
            "number" or "integer" => value is int or double or long,
            // Jinja2 `iterable` is `iter(value)` succeeding: strings ARE iterable. Llama-3.1's template relies on it
            // (`message.content is mapping or message.content is iterable` -> tojson), and both reference
            // Jinja2 and llama.cpp render a string tool result as a quoted/escaped JSON string.
            "iterable" => value is IEnumerable,
            // LFM3 render_value: `v is boolean` selects the "true"/"false" spelling of tool-call arguments.
            "boolean" => value is bool,
            "float" => value is double or float,
            "true" => value is true,
            "false" => value is false,
            "callable" => false, // we don't support callable test
            // Jinja2 `sameas`: identity (`is`). Singletons (none, true, false) are the use case; an Undefined operand is never the same as a literal.
            "sameas" => SameAs(value, expr.Argument is null ? Undefined : EvalExpr(expr.Argument)),
            _ => throw new JinjaException($"Unknown test: {expr.TestName}")
        };
        return expr.Negated ? !result : result;
    }

    private object? EvalSlice(SliceExpr expr)
    {
        var obj = EvalExpr(expr.Object);
        int? startVal = expr.Start != null ? ToInt(EvalExpr(expr.Start)) : null;
        int? stopVal = expr.Stop != null ? ToInt(EvalExpr(expr.Stop)) : null;
        int? stepVal = expr.Step != null ? ToInt(EvalExpr(expr.Step)) : null;

        if (obj is string s)
        {
            var sliced = SliceSequence(s.Length, startVal, stopVal, stepVal, i => s[i]);
            var sb = new StringBuilder(sliced.Count);
            foreach (var c in sliced) sb.Append((char)c!);
            return sb.ToString();
        }

        if (obj is IList list)
            return SliceSequence(list.Count, startVal, stopVal, stepVal, i => list[i]);

        return Undefined;
    }

    /// <summary>
    /// Applies Python slice semantics (including negative <paramref name="stepVal"/> for reversal,
    /// e.g. <c>[::-1]</c>) over a sequence of <paramref name="length"/> items. Index normalization
    /// follows CPython's <c>PySlice_AdjustIndices</c>.
    /// </summary>
    private static List<object?> SliceSequence(int length, int? startVal, int? stopVal, int? stepVal, Func<int, object?> get)
    {
        int step = stepVal ?? 1;
        var result = new List<object?>();
        if (step == 0) throw new JinjaException("Slice step cannot be zero"); // CPython: ValueError("slice step cannot be zero")

        int lower, upper;
        if (step < 0) { lower = -1; upper = length - 1; }
        else { lower = 0; upper = length; }

        int start;
        if (startVal is null) start = step < 0 ? upper : lower;
        else
        {
            start = startVal.Value;
            if (start < 0) start = Math.Max(start + length, lower);
            else start = Math.Min(start, upper);
        }

        int stop;
        if (stopVal is null) stop = step < 0 ? lower : upper;
        else
        {
            stop = stopVal.Value;
            if (stop < 0) stop = Math.Max(stop + length, lower);
            else stop = Math.Min(stop, upper);
        }

        if (step > 0)
            for (int i = start; i < stop; i += step) result.Add(get(i));
        else
            for (int i = start; i > stop; i += step) result.Add(get(i));

        return result;
    }

    // ── Scope management ──

    private void PushScope() => _scopes.Add(new Dictionary<string, object?>());

    private void PopScope() => _scopes.RemoveAt(_scopes.Count - 1);

    private void SetVariable(string name, object? value)
    {
        _scopes[^1][name] = value;
    }

    private object? LookupVariable(string name)
    {
        for (int i = _scopes.Count - 1; i >= 0; i--)
        {
            if (_scopes[i].TryGetValue(name, out var value))
                return value;
        }
        return Undefined;
    }

    // ── Type helpers ──

    internal static bool IsTruthy(object? value)
    {
        if (value is null || ReferenceEquals(value, Undefined))
            return false;
        if (value is bool b) return b;
        if (value is int i) return i != 0;
        if (value is double d) return d != 0.0;
        if (value is string s) return s.Length > 0;
        if (value is ICollection c) return c.Count > 0;
        return true;
    }

    internal static string Stringify(object? value)
    {
        if (value is null || ReferenceEquals(value, Undefined))
            return "";
        if (value is bool b)
            return b ? "True" : "False";
        if (value is string s)
            return s;
        // Invariant culture: a float literal such as Inkling 2's default `0.9` effort must not render as "0,9" on a de-DE / fr-FR host.
        if (value is int or double or long)
            return Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture)!;
        if (value is IList list)
            return "[" + string.Join(", ", list.Cast<object?>().Select(item => StringifyRepr(item))) + "]";
        if (value is Dictionary<string, object?> dict)
            return "{" + string.Join(", ", dict.Select(kvp => $"'{kvp.Key}': {StringifyRepr(kvp.Value)}")) + "}";
        return value.ToString() ?? "";
    }

    private static string StringifyRepr(object? value)
    {
        if (value is string s) return $"'{s}'";
        return Stringify(value);
    }

    private static string ToJson(object? value, int indent = 0)
    {
        if (value is null || ReferenceEquals(value, Undefined))
            return "null";
        if (value is bool b)
            return b ? "true" : "false";
        if (value is int i)
            return i.ToString();
        if (value is double d)
            return d.ToString("G", System.Globalization.CultureInfo.InvariantCulture);
        if (value is string s)
            return JsonQuoteString(s);
        if (value is Dictionary<string, object?> dict)
            return SerializeDictToJson(dict, indent, 0);
        if (value is IList list)
            return SerializeListToJson(list, indent, 0);
        // Fallback for unexpected types — avoid reflection-based JsonSerializer.Serialize(object)
        // for Native AOT compatibility. All known Jinja value types are handled above.
        return value.ToString() ?? "null";
    }

    /// <summary>
    /// JSON-escapes a string and wraps it in double quotes (RFC 8259 §7).
    /// Trim/AOT-safe replacement for <c>JsonSerializer.Serialize(string)</c>.
    /// </summary>
    private static string JsonQuoteString(string s)
    {
        // Fast path: most template strings (dict keys like "role", "content", tool names)
        // contain no characters requiring JSON escaping. Avoid StringBuilder allocation.
        var needsEscape = false;
        foreach (var c in s)
        {
            if (c is '"' or '\\' || c < ' ') { needsEscape = true; break; }
        }

        if (!needsEscape)
            return string.Concat("\"", s, "\"");

        var sb = new StringBuilder(s.Length + 8);
        sb.Append('"');
        foreach (var c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\b': sb.Append("\\b"); break;
                case '\f': sb.Append("\\f"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < ' ')
                    {
                        // Zero-alloc hex escape — control chars are always 00xx
                        sb.Append("\\u00");
                        sb.Append("0123456789ABCDEF"[(c >> 4) & 0xF]);
                        sb.Append("0123456789ABCDEF"[c & 0xF]);
                    }
                    else
                        sb.Append(c);
                    break;
            }
        }
        sb.Append('"');
        return sb.ToString();
    }

    private static string SerializeDictToJson(Dictionary<string, object?> dict, int indent, int depth)
    {
        if (indent <= 0)
        {
            var sb = new StringBuilder();
            sb.Append('{');
            bool first = true;
            foreach (var kvp in dict)
            {
                if (!first) sb.Append(", ");
                first = false;
                sb.Append(JsonQuoteString(kvp.Key));
                sb.Append(": ");
                sb.Append(ToJson(kvp.Value));
            }
            sb.Append('}');
            return sb.ToString();
        }

        var isb = new StringBuilder();
        isb.Append("{\n");
        string childIndent = new(' ', indent * (depth + 1));
        string closingIndent = new(' ', indent * depth);
        bool ifirst = true;
        foreach (var kvp in dict)
        {
            if (!ifirst) isb.Append(",\n");
            ifirst = false;
            isb.Append(childIndent);
            isb.Append(JsonQuoteString(kvp.Key));
            isb.Append(": ");
            isb.Append(SerializeValueToJson(kvp.Value, indent, depth + 1));
        }
        isb.Append('\n');
        isb.Append(closingIndent);
        isb.Append('}');
        return isb.ToString();
    }

    private static string SerializeListToJson(IList list, int indent, int depth)
    {
        if (indent <= 0)
        {
            var sb = new StringBuilder();
            sb.Append('[');
            for (int i = 0; i < list.Count; i++)
            {
                if (i > 0) sb.Append(", ");
                sb.Append(ToJson(list[i]));
            }
            sb.Append(']');
            return sb.ToString();
        }

        var isb = new StringBuilder();
        isb.Append("[\n");
        string childIndent = new(' ', indent * (depth + 1));
        string closingIndent = new(' ', indent * depth);
        for (int i = 0; i < list.Count; i++)
        {
            if (i > 0) isb.Append(",\n");
            isb.Append(childIndent);
            isb.Append(SerializeValueToJson(list[i], indent, depth + 1));
        }
        isb.Append('\n');
        isb.Append(closingIndent);
        isb.Append(']');
        return isb.ToString();
    }

    private static string SerializeValueToJson(object? value, int indent, int depth)
    {
        if (value is Dictionary<string, object?> dict)
            return SerializeDictToJson(dict, indent, depth);
        if (value is IList list)
            return SerializeListToJson(list, indent, depth);
        return ToJson(value);
    }

    private static new bool Equals(object? a, object? b)
    {
        if (a is null || ReferenceEquals(a, Undefined))
            return b is null || ReferenceEquals(b, Undefined);
        if (b is null || ReferenceEquals(b, Undefined))
            return false;

        // Numeric comparison
        if (a is int ai && b is int bi) return ai == bi;
        if (IsNumber(a) && IsNumber(b)) return ToDouble(a) == ToDouble(b);

        return a.Equals(b);
    }

    private static int Compare(object? a, object? b)
    {
        if (IsNumber(a) && IsNumber(b))
            return ToDouble(a).CompareTo(ToDouble(b));
        if (a is string sa && b is string sb)
            return string.Compare(sa, sb, StringComparison.Ordinal);
        return 0;
    }

    private static bool Contains(object? container, object? item)
    {
        if (container is string s && item is string sub)
            return s.Contains(sub, StringComparison.Ordinal);
        if (container is string s2 && item is not null)
            return s2.Contains(Stringify(item), StringComparison.Ordinal);
        if (container is IList list)
        {
            foreach (var element in list)
                if (Equals(element, item))
                    return true;
            return false;
        }
        if (container is Dictionary<string, object?> dict)
            return item is string key && dict.ContainsKey(key);
        return false;
    }

    private static object? Add(object? a, object? b)
    {
        if (a is string sa)
            return sa + Stringify(b);
        if (a is int ia && b is int ib) return ia + ib;
        if (IsNumber(a) && IsNumber(b)) return ToDouble(a) + ToDouble(b);
        if (a is IList la && b is IList lb)
        {
            var result = new List<object?>(la.Cast<object?>());
            result.AddRange(lb.Cast<object?>());
            return result;
        }
        return Stringify(a) + Stringify(b);
    }

    private static object? Subtract(object? a, object? b)
    {
        if (a is int ia && b is int ib) return ia - ib;
        if (IsNumber(a) && IsNumber(b)) return ToDouble(a) - ToDouble(b);
        throw new JinjaException("Cannot subtract non-numbers");
    }

    private static object? Multiply(object? a, object? b)
    {
        if (a is int ia && b is int ib) return ia * ib;
        if (IsNumber(a) && IsNumber(b)) return ToDouble(a) * ToDouble(b);
        // String repetition: "abc" * 3
        if (a is string s && b is int n) return string.Concat(Enumerable.Repeat(s, n));
        throw new JinjaException("Cannot multiply");
    }

    private static object? Divide(object? a, object? b)
    {
        if (IsNumber(a) && IsNumber(b)) return ToDouble(a) / ToDouble(b);
        throw new JinjaException("Cannot divide non-numbers");
    }

    private static object? Modulo(object? a, object? b)
    {
        if (a is int ia && b is int ib) return ia % ib;
        if (IsNumber(a) && IsNumber(b)) return ToDouble(a) % ToDouble(b);
        throw new JinjaException("Cannot modulo non-numbers");
    }

    private static bool IsNumber(object? v) => v is int or double or long or float;

    private static double ToDouble(object? v) => Convert.ToDouble(v);

    private static int ToInt(object? v) => Convert.ToInt32(v);

    private static List<object?> RangeWithStep(int start, int stop, int step)
    {
        if (step == 0) throw new JinjaException("range() step must not be zero");
        var result = new List<object?>();
        if (step > 0)
            for (int i = start; i < stop; i += step) result.Add(i);
        else
            for (int i = start; i > stop; i += step) result.Add(i);
        return result;
    }

    private static object? GetLength(object? v)
    {
        if (v is string s) return s.Length;
        if (v is ICollection c) return c.Count;
        if (v is IList l) return l.Count;
        return 0;
    }

    private static object? GetFirst(object? v)
    {
        if (v is IList list && list.Count > 0) return list[0];
        if (v is string s && s.Length > 0) return s[0].ToString();
        return null;
    }

    private static object? GetLast(object? v)
    {
        if (v is IList list && list.Count > 0) return list[^1];
        if (v is string s && s.Length > 0) return s[^1].ToString();
        return null;
    }

    private static IEnumerable<object?> ToEnumerable(object? value)
    {
        if (value is IList list)
            return list.Cast<object?>();
        if (value is Dictionary<string, object?> dict)
            return dict.Select(kvp => (object?)kvp);
        if (value is IEnumerable<object?> enumerable)
            return enumerable;
        if (value is string s)
            return s.Select(c => (object?)c.ToString());
        return [];
    }

    private static List<object?> ToList(IEnumerable e)
    {
        var result = new List<object?>();
        foreach (var item in e)
            result.Add(item);
        return result;
    }

    private static object? GetDictItems(object? input)
    {
        if (input is Dictionary<string, object?> dict)
            return dict.Select(kvp => (object?)new List<object?> { kvp.Key, kvp.Value }).ToList();
        return new List<object?>();
    }

    /// <summary>Jinja2 <c>dictsort</c>: (key, value) pairs ordered by key, case-insensitive (default).</summary>
    private static object? DictSort(object? input, bool caseSensitive = false)
    {
        if (input is Dictionary<string, object?> dict)
            return dict.OrderBy(kvp => kvp.Key, caseSensitive ? StringComparer.Ordinal : StringComparer.OrdinalIgnoreCase)
                       .Select(kvp => (object?)new List<object?> { kvp.Key, kvp.Value }).ToList();
        return new List<object?>();
    }

    /// <summary>
    /// <c>tojson</c> with Python <c>json.dumps</c> keyword semantics (HF's filter: <c>ensure_ascii=False</c>): <c>indent</c>, <c>separators=(item, key)</c>
    /// and <c>sort_keys</c>. Without an indent the default separators are <c>", "</c> / <c>": "</c>; with an indent they are <c>","</c> / <c>": "</c>
    /// and every item starts on its own line. Explicit separators are used verbatim.
    /// </summary>
    private static string ToJsonWithOptions(object? value, Dictionary<string, object?> kwargs, IReadOnlyList<object?> positional)
    {
        int indent = kwargs.TryGetValue("indent", out var ind) && ind is not null ? ToInt(ind) : positional.Count > 0 ? ToInt(positional[0]) : 0;
        string itemSep = indent > 0 ? "," : ", ", keySep = ": ";
        if (kwargs.TryGetValue("separators", out var sepObj) && sepObj is IList { Count: 2 } sep)
        {
            itemSep = Stringify(sep[0]); keySep = Stringify(sep[1]);
        }
        bool sortKeys = kwargs.TryGetValue("sort_keys", out var sk) && IsTruthy(sk);
        var sb = new StringBuilder();
        WriteJson(sb, value, indent, itemSep, keySep, sortKeys, 0);
        return sb.ToString();
    }

    private static void WriteJson(StringBuilder sb, object? value, int indent, string itemSep, string keySep, bool sortKeys, int depth)
    {
        void NewLine(int d) { if (indent > 0) sb.Append('\n').Append(' ', indent * d); }
        switch (value)
        {
            case Dictionary<string, object?> dict:
            {
                if (dict.Count == 0) { sb.Append("{}"); return; }
                sb.Append('{');
                bool first = true;
                foreach (var kvp in sortKeys ? dict.OrderBy(k => k.Key, StringComparer.Ordinal) : dict.AsEnumerable())
                {
                    if (!first) sb.Append(itemSep);
                    first = false;
                    NewLine(depth + 1);
                    sb.Append(JsonQuoteString(kvp.Key)).Append(keySep);
                    WriteJson(sb, kvp.Value, indent, itemSep, keySep, sortKeys, depth + 1);
                }
                NewLine(depth);
                sb.Append('}');
                return;
            }
            case IList list when value is not string:
            {
                if (list.Count == 0) { sb.Append("[]"); return; }
                sb.Append('[');
                for (int i = 0; i < list.Count; i++)
                {
                    if (i > 0) sb.Append(itemSep);
                    NewLine(depth + 1);
                    WriteJson(sb, list[i], indent, itemSep, keySep, sortKeys, depth + 1);
                }
                NewLine(depth);
                sb.Append(']');
                return;
            }
            default:
                sb.Append(ToJson(value));
                return;
        }
    }

    private static object? JoinFilter(object? input, IReadOnlyList<object?> args)
    {
        var separator = args.Count > 0 ? Stringify(args[0]) : "";
        if (input is IList list)
            return string.Join(separator, list.Cast<object?>().Select(Stringify));
        return Stringify(input);
    }

    private static object? ReplaceFilter(object? input, IReadOnlyList<object?> args)
    {
        if (input is string s && args.Count >= 2)
            return s.Replace(Stringify(args[0]), Stringify(args[1]));
        return input;
    }

    private static object? SelectAttrFilter(object? input, IReadOnlyList<object?> args)
    {
        if (input is not IList list || args.Count < 1)
            return input;

        var attrName = Stringify(args[0]);
        var result = new List<object?>();

        foreach (var item in list)
        {
            if (item is Dictionary<string, object?> dict && dict.TryGetValue(attrName, out var val))
            {
                if (args.Count == 1)
                {
                    if (IsTruthy(val)) result.Add(item);
                }
                else if (args.Count >= 3)
                {
                    var op = Stringify(args[1]);
                    var expected = args[2];
                    bool match = op switch
                    {
                        "equalto" or "==" or "eq" => Equals(val, expected),
                        "ne" or "!=" => !Equals(val, expected),
                        _ => false
                    };
                    if (match) result.Add(item);
                }
            }
        }

        return result;
    }

    private static object? MapFilter(object? input, IReadOnlyList<object?> args)
    {
        if (input is not IList list || args.Count < 1)
            return input;

        var attr = Stringify(args[0]);
        if (attr == "attribute" && args.Count >= 2)
            attr = Stringify(args[1]);

        var result = new List<object?>();
        foreach (var item in list)
        {
            if (item is Dictionary<string, object?> dict && dict.TryGetValue(attr, out var val))
                result.Add(val);
            else
                result.Add(Undefined);
        }
        return result;
    }

    private static object? AppendToList(IList list, List<object?> args)
    {
        if (args.Count > 0) list.Add(args[0]);
        return null; // append returns None in Python
    }

    private static object? InsertIntoList(IList list, List<object?> args)
    {
        if (args.Count >= 2 && args[0] is int idx)
            list.Insert(idx, args[1]);
        return null;
    }

    private static object? UpdateDict(Dictionary<string, object?> dict, List<object?> args)
    {
        if (args.Count > 0 && args[0] is Dictionary<string, object?> other)
        {
            foreach (var kvp in other)
                dict[kvp.Key] = kvp.Value;
        }
        return null;
    }

    private static string FormatStrftime(DateTime dt, string pythonFormat)
    {
        var sb = new StringBuilder(pythonFormat.Length);
        for (int i = 0; i < pythonFormat.Length; i++)
        {
            if (pythonFormat[i] == '%' && i + 1 < pythonFormat.Length)
            {
                char spec = pythonFormat[++i];
                sb.Append(spec switch
                {
                    'd' => dt.Day.ToString("D2"),
                    'm' => dt.Month.ToString("D2"),
                    'Y' => dt.Year.ToString("D4"),
                    'H' => dt.Hour.ToString("D2"),
                    'M' => dt.Minute.ToString("D2"),
                    'S' => dt.Second.ToString("D2"),
                    'b' => dt.ToString("MMM", System.Globalization.CultureInfo.InvariantCulture),
                    'B' => dt.ToString("MMMM", System.Globalization.CultureInfo.InvariantCulture),
                    'A' => dt.ToString("dddd", System.Globalization.CultureInfo.InvariantCulture),
                    'a' => dt.ToString("ddd", System.Globalization.CultureInfo.InvariantCulture),
                    'I' => (dt.Hour % 12 == 0 ? 12 : dt.Hour % 12).ToString("D2"),
                    'p' => dt.Hour >= 12 ? "PM" : "AM",
                    '%' => "%",
                    _ => $"%{spec}" // unknown → pass through
                });
            }
            else
            {
                sb.Append(pythonFormat[i]);
            }
        }
        return sb.ToString();
    }

    /// <summary>
    /// Python <c>str.strip/lstrip/rstrip([chars])</c>: with no argument (or <c>None</c>) trims whitespace; with a string argument trims exactly the
    /// characters in that SET (so <c>strip('\n')</c> leaves spaces alone, which Mellum's / Qwen3's <c>reasoning_content.strip('\n')</c> depends on).
    /// </summary>
    private static string PyStrip(string s, IReadOnlyList<object?> args, bool leading, bool trailing)
    {
        if (args.Count == 0 || args[0] is null)
            return leading && trailing ? s.Trim() : leading ? s.TrimStart() : s.TrimEnd();
        char[] set = Stringify(args[0]).ToCharArray();
        if (set.Length == 0) return s;   // Python: "  x ".strip("") trims nothing (.NET Trim(empty) would trim whitespace)
        return leading && trailing ? s.Trim(set) : leading ? s.TrimStart(set) : s.TrimEnd(set);
    }
}

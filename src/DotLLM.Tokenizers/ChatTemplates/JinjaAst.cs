namespace DotLLM.Tokenizers.ChatTemplates;

// ── Template Nodes (statements that produce output or control flow) ──

internal interface ITemplateNode { }

internal sealed record TextNode(string Text) : ITemplateNode;

internal sealed record ExpressionOutputNode(IExpression Expression) : ITemplateNode;

internal sealed record ForNode(
    string VariableName,
    string? SecondVariableName, // for "key, value in dict" unpacking
    IExpression Iterable,
    IReadOnlyList<ITemplateNode> Body,
    IReadOnlyList<ITemplateNode>? ElseBody,
    IExpression? Filter = null) : ITemplateNode; // "for x in seq if cond": cond is evaluated per item BEFORE iteration (loop.* counts the survivors)

internal sealed record IfNode(
    IReadOnlyList<(IExpression Condition, IReadOnlyList<ITemplateNode> Body)> Branches,
    IReadOnlyList<ITemplateNode>? ElseBody) : ITemplateNode;

internal sealed record SetNode(string Name, IExpression Value) : ITemplateNode;

/// <summary>Block set: <c>{% set x %}...{% endset %}</c> captures the rendered body as a string (#770).</summary>
internal sealed record SetBlockNode(string Name, IReadOnlyList<ITemplateNode> Body) : ITemplateNode;

internal sealed record SetAttributeNode(
    string ObjectName, string AttributeName, IExpression Value) : ITemplateNode;

/// <summary>
/// <c>{% macro name(params) %}...{% endmacro %}</c>. Parameters may declare a default
/// expression (<c>param=expr</c>); parameters without one carry a <see langword="null"/> default
/// and are <see cref="JinjaEvaluator.Undefined"/> when the call site omits them.
/// </summary>
internal sealed record MacroNode(
    string Name,
    IReadOnlyList<(string Name, IExpression? Default)> Parameters,
    IReadOnlyList<ITemplateNode> Body) : ITemplateNode;

// ── Root ──

internal sealed record JinjaTemplate(IReadOnlyList<ITemplateNode> Nodes);

// ── Expression Nodes ──

internal interface IExpression { }

internal sealed record LiteralExpr(object? Value) : IExpression;

internal sealed record IdentifierExpr(string Name) : IExpression;

internal sealed record MemberAccessExpr(IExpression Object, string Member) : IExpression;

internal sealed record IndexAccessExpr(IExpression Object, IExpression Index) : IExpression;

internal sealed record BinaryExpr(IExpression Left, BinaryOp Op, IExpression Right) : IExpression;

internal sealed record UnaryExpr(UnaryOp Op, IExpression Operand) : IExpression;

/// <summary>A <c>name=value</c> argument of a filter call (<c>tojson(sort_keys=true)</c>); only filters that read keywords look at the name.</summary>
internal sealed record KwArgExpr(string Name, IExpression Value) : IExpression;

internal sealed record FilterExpr(IExpression Input, string FilterName, IReadOnlyList<IExpression> Args) : IExpression;

internal sealed record ConditionalExpr(IExpression TrueValue, IExpression Condition, IExpression FalseValue) : IExpression;

internal sealed record FunctionCallExpr(string Name, IReadOnlyList<(string? Name, IExpression Value)> Args) : IExpression;

internal sealed record MethodCallExpr(IExpression Object, string MethodName, IReadOnlyList<IExpression> Args) : IExpression;

internal sealed record IsDefinedExpr(IExpression Target, bool Negated) : IExpression;

internal sealed record IsTestExpr(IExpression Target, string TestName, bool Negated, IExpression? Argument = null) : IExpression;

internal sealed record ListExpr(IReadOnlyList<IExpression> Items) : IExpression;

internal sealed record DictExpr(IReadOnlyList<(IExpression Key, IExpression Value)> Pairs) : IExpression;

internal sealed record SliceExpr(IExpression Object, IExpression? Start, IExpression? Stop, IExpression? Step = null) : IExpression;

// ── Operators ──

internal enum BinaryOp
{
    Add, Subtract, Multiply, Divide, Modulo,
    Eq, Ne, Lt, Gt, Le, Ge,
    And, Or,
    In,
    Concat // ~ (string concatenation)
}

internal enum UnaryOp
{
    Not, Negate
}

namespace DotLLM.Core.Configuration;

/// <summary>
/// A stop token that does not end the turn while the model is inside a thinking message (#2526). Inkling 2 / Neutrino-2 close the thinking message
/// with <c>&lt;|end_message|&gt;</c> and then open a text message; the same token after the text message ends the answer. The engine resolves both
/// texts to single vocabulary ids; the stop token is removed from the plain end-of-generation set and re-added behind this gate.
/// </summary>
/// <param name="StopText">Text of the stop token, e.g. <c>&lt;|end_message|&gt;</c>.</param>
/// <param name="OpenText">Text of the token that opens the gated message, e.g. <c>&lt;|content_thinking|&gt;</c>.</param>
public sealed record TokenStopGate(string StopText, string OpenText);

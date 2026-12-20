namespace DotLLM.Core.Vision;

/// <summary>
/// Prompt-side image bookkeeping shared by every backend. The chat template renders ONE placeholder token per image (Inkling 2:
/// <c>&lt;|content_image|&gt;&lt;|unused_200054|&gt;</c>); the processor widens it to as many placeholder positions as the image has embedding rows
/// (HF <c>Inkling2Processor</c>), and the embeddings replace those positions' token embeddings.
/// </summary>
public static class ImagePlaceholders
{
    /// <summary>
    /// Replaces the first <paramref name="tokensPerImage"/>.Length occurrences of <paramref name="placeholderId"/> in <paramref name="ids"/> by
    /// <c>tokensPerImage[i]</c> copies. Returns the new ids and each image's start position in them.
    /// </summary>
    /// <remarks><paramref name="startId"/> / <paramref name="endId"/> (Muse Glimmer <c>&lt;|image_start|&gt;</c> / <c>&lt;|image_end|&gt;</c>) are written around each image's run; <c>Starts</c> still points at the first image row.</remarks>
    /// <exception cref="ArgumentException">The prompt has fewer placeholders than images, or more (an unmatched placeholder would be fed as a real token).</exception>
    public static (int[] Ids, int[] Starts) Expand(ReadOnlySpan<int> ids, int placeholderId, IReadOnlyList<int> tokensPerImage, int? startId = null, int? endId = null)
    {
        int found = 0;
        foreach (int id in ids) if (id == placeholderId) found++;
        if (found != tokensPerImage.Count)
            throw new ArgumentException($"the prompt has {found} image placeholder(s) but {tokensPerImage.Count} image(s) were supplied.");
        long extra = 0;
        foreach (int n in tokensPerImage) extra += n - 1 + (startId.HasValue ? 1 : 0) + (endId.HasValue ? 1 : 0);
        var result = new int[ids.Length + extra];
        var starts = new int[tokensPerImage.Count];
        int w = 0, img = 0;
        foreach (int id in ids)
        {
            if (id == placeholderId)
            {
                if (startId is int sid) result[w++] = sid;
                starts[img] = w;
                for (int k = 0; k < tokensPerImage[img]; k++) result[w++] = placeholderId;
                if (endId is int eid) result[w++] = eid;
                img++;
            }
            else result[w++] = id;
        }
        return (result, starts);
    }
}

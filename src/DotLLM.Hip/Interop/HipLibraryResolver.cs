using System.Reflection;
using System.Runtime.InteropServices;

namespace DotLLM.Hip.Interop;

/// <summary>
/// Resolves "amdhip64" and "hipblas" library names to platform-specific paths.
/// Linux: libamdhip64.so, libhipblas.so. Windows: amdhip64.dll, hipblas.dll.
/// </summary>
internal static class HipLibraryResolver
{
    private static readonly bool Registered;

    /// <summary>
    /// Issue #504: see <c>CudaLibraryResolver</c>'s note — the flag-based guard claimed the flag
    /// before installing the resolver, so a concurrent caller could return early and then P/Invoke
    /// <c>amdhip64</c>/<c>hipblas</c> with no mapping. The type-initialization lock closes that window.
    /// </summary>
    static HipLibraryResolver()
    {
        NativeLibrary.SetDllImportResolver(
            typeof(HipLibraryResolver).Assembly,
            ResolveHipLibrary);
        Registered = true;
    }

    /// <summary>
    /// Ensures the resolver is installed; guaranteed complete on return. The body reads
    /// <see cref="Registered"/> so the type-initialization trigger cannot be elided.
    /// </summary>
    internal static void Register()
    {
        if (!Registered)
            throw new InvalidOperationException("HIP library resolver registration did not complete.");
    }

    private static nint ResolveHipLibrary(
        string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName == "amdhip64")
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                // Prefer the versioned runtimes. System32\amdhip64.dll is a legacy HIP 5.7 shim
                // (hipRuntimeGetVersion 50732000) that rejects gfx1151 code objects with
                // hipErrorInvalidKernelFile (218); amdhip64_7.dll / _6.dll load them fine (#1336).
                foreach (var name in new[] { "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll" })
                {
                    if (NativeLibrary.TryLoad(name, out nint handle))
                        return handle;
                }
            }
            else
            {
                // Modern ROCm uses libamdhip64.so.<major>; try a few flavors.
                foreach (var name in new[] { "libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.5" })
                {
                    if (NativeLibrary.TryLoad(name, out nint h))
                        return h;
                }
            }
        }

        if (libraryName == "hipblas")
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                if (NativeLibrary.TryLoad("hipblas.dll", out nint handle))
                    return handle;
            }
            else
            {
                foreach (var name in new[] { "libhipblas.so", "libhipblas.so.2", "libhipblas.so.1", "libhipblas.so.0" })
                {
                    if (NativeLibrary.TryLoad(name, out nint h))
                        return h;
                }
            }
        }

        return 0; // fall through to default resolution
    }
}

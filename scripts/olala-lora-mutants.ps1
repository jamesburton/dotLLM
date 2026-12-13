# GPU-only mutation run for the CUDA Olala LoRA kernels (#1984, epic #2143). Run on the CUDA box (RTX 3060) AFTER a clean `CudaOlalaLoraTests` pass and a
# `dotnet build -c Release` of tests/DotLLM.Tests.Integration. Requires nvcc (CUDA 12.8) and the MSVC host compiler on PATH.
#
# Each mutant is a deliberately wrong edit of native/kernels/olala.cu. The script rebuilds ONLY olala_f32act.ptx (the F32-activation control arm that
# CudaOlalaLoraTests gates at float level), drops it into the test output, runs the test(s) that must catch it, and restores the good PTX at the end.
# A mutant that SURVIVES (the named tests pass) is a finding: the suite cannot see that bug. Commit before running (the script never touches the working tree:
# it edits copies under $env:TEMP).
#
#   .\scripts\olala-lora-mutants.ps1                 # all mutants, runs the tests
#   .\scripts\olala-lora-mutants.ps1 -GenerateOnly   # only prove every patch applies and compiles (no GPU needed beyond nvcc)
#   .\scripts\olala-lora-mutants.ps1 -Only M05
param(
    [string]$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
    [string]$Config = "Release",
    [string]$Only = "",
    [switch]$GenerateOnly
)
$ErrorActionPreference = "Stop"
$cuPath = Join-Path $Repo "native\kernels\olala.cu"
$ptxOut = Join-Path $Repo "tests\DotLLM.Tests.Integration\bin\$Config\net10.0\ptx\olala_f32act.ptx"
$work = Join-Path $env:TEMP ("olala-lora-mut-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $work | Out-Null
$results = Join-Path $work "results.txt"
$good = Join-Path $work "good-f32act.ptx"
if (-not $GenerateOnly) { Copy-Item $ptxOut $good }

$single = 'FullyQualifiedName~DotLLM.Tests.Integration.Cuda.CudaOlalaLoraTests&DisplayName~SingleSite_ControlArm'
$mutants = @(
    @{ Name = "M01_router_delta_dropped"; Find = 's \+= lScale \* d;'; Replace = 's += 0.0f * d;'; Filter = "$single&DisplayName~ffn_gate_inp" },
    @{ Name = "M02_router_delta_after_sigmoid"; Find = '(?s)if \(lRank > 0\)\s*\{\s*float d = 0\.0f;.*?s \+= lScale \* d;\s*\}\s*float g = sigmoidf_\(s\);';
       Replace = 'float dd = 0.0f; if (lRank > 0) { for (int r = 0; r < lRank; ++r) dd += __half2float(lA[(size_t)e * lRank + r]) * ldTmp(lTmp, (size_t)t * lRank + r, lMode); } float g = sigmoidf_(s) + lScale * dd;';
       Filter = "$single&DisplayName~ffn_gate_inp" },
    @{ Name = "M03_router_A_stride"; Find = 'lA\[\(size_t\)e \* lRank \+ r\]'; Replace = 'lA[(size_t)e + r]'; Filter = "$single&DisplayName~ffn_gate_inp" },
    @{ Name = "M04_expert_up_no_relu2"; Find = '(?s)(olala_lora_moe_up_apply.*?)v = fmaxf\(v, 0\.0f\);\s*stA\(y \+ \(size_t\)a \* outDim \+ m, v \* v\);';
       Replace = '$1stA(y + (size_t)a * outDim + m, v);'; Filter = "$single&DisplayName~ffn_up_exps" },
    @{ Name = "M05_expert_up_relu2_only_for_adapted"; Find = '(?s)(olala_lora_moe_up_apply.*?)v = fmaxf\(v, 0\.0f\);\s*stA\(y \+ \(size_t\)a \* outDim \+ m, v \* v\);';
       Replace = '$1if (A) { v = fmaxf(v, 0.0f); v *= v; } stA(y + (size_t)a * outDim + m, v);';
       Filter = 'FullyQualifiedName~DotLLM.Tests.Integration.Cuda.CudaOlalaLoraTests&DisplayName~PartialExperts' },
    @{ Name = "M06_expert_down_unweighted"; Find = 'total \+= wts\[a\] \* acc;'; Replace = 'total += acc;'; Filter = "$single&DisplayName~ffn_down_exps" },
    @{ Name = "M07_expert_down_input_row"; Find = '\(xPerSlot \? a : a / K\)'; Replace = '(a / K)'; Filter = "$single&DisplayName~ffn_down_exps" },
    @{ Name = "M08_dense_apply_always_relu2"; Find = 'if \(epi == 1\) \{ v = fmaxf\(v, 0\.0f\); v \*= v; \}\s*stA\(p, v\);'; Replace = '{ v = fmaxf(v, 0.0f); v *= v; } stA(p, v);'; Filter = "$single&DisplayName~attn_q" },
    @{ Name = "M09_dense_apply_scale_dropped"; Find = 'float v = ldA\(p\) \+ scale \* acc\[j\];'; Replace = 'float v = ldA(p) + acc[j];'; Filter = "$single&DisplayName~ssm_in" },
    @{ Name = "M10_dense_stage1_row_stride"; Find = 'ldA\(x \+ \(size_t\)\(t0 \+ j\) \* inDim \+ k\)'; Replace = 'ldA(x + (size_t)t0 * inDim + k)'; Filter = "$single&DisplayName~attn_gate" },
    @{ Name = "M11_moe_up_ignores_epi"; Find = 'if \(epi == 1\) \{ v = fmaxf\(v, 0\.0f\); v \*= v; \} stA\(Y \+ \(size_t\)a \* Out \+ row, v\);'; Replace = '{ v = fmaxf(v, 0.0f); v *= v; } stA(Y + (size_t)a * Out + row, v);'; Filter = "$single&DisplayName~ffn_up_exps" },
    @{ Name = "M12_tmp_rne_replaced_by_truncation"; Find = 'else if \(mode == 1\) reinterpret_cast<bf16_t\*>\(tmp\)\[i\] = f2bf\(v\);'; Replace = 'else if (mode == 1) reinterpret_cast<bf16_t*>(tmp)[i] = (bf16_t)(__float_as_uint(v) >> 16);';
       Filter = 'FullyQualifiedName~DotLLM.Tests.Integration.Cuda.CudaOlalaLoraTests&DisplayName~TmpRounding' }
)
if ($Only) { $mutants = $mutants | Where-Object { $_.Name -like "$Only*" } }

$src = [IO.File]::ReadAllText($cuPath)
foreach ($m in $mutants) {
    $dir = Join-Path $work $m.Name
    New-Item -ItemType Directory -Path $dir | Out-Null
    if (-not [regex]::IsMatch($src, $m.Find)) { "$($m.Name): PATCH DID NOT APPLY (olala.cu changed; update the pattern)" | Tee-Object -FilePath $results -Append; continue }
    $mut = [regex]::Replace($src, $m.Find, $m.Replace, 1)
    if ($mut -eq $src) { "$($m.Name): PATCH IS A NO-OP" | Tee-Object -FilePath $results -Append; continue }
    [IO.File]::WriteAllText((Join-Path $dir "olala.cu"), $mut)
    [IO.File]::WriteAllText((Join-Path $dir "olala_f32act.cu"), "#define OLALA_ACT_F32 1`r`n#include `"olala.cu`"`r`n")
    & nvcc -ptx -arch=compute_75 -o (Join-Path $dir "mut.ptx") (Join-Path $dir "olala_f32act.cu") 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { "$($m.Name): nvcc FAILED" | Tee-Object -FilePath $results -Append; continue }
    if ($GenerateOnly) { "$($m.Name): patch applies, compiles ($((Get-Item (Join-Path $dir 'mut.ptx')).Length) bytes)" | Tee-Object -FilePath $results -Append; continue }
    Copy-Item (Join-Path $dir "mut.ptx") $ptxOut -Force
    & dotnet test (Join-Path $Repo "tests\DotLLM.Tests.Integration\DotLLM.Tests.Integration.csproj") -c $Config --no-build --filter $m.Filter 2>&1 | Out-File (Join-Path $dir "test.log")
    $verdict = if ($LASTEXITCODE -ne 0) { "KILLED (the test failed, as required)" } else { "SURVIVED  <-- finding: the suite cannot see this bug" }
    "$($m.Name): $verdict  [$($m.Filter)]" | Tee-Object -FilePath $results -Append
}
if (-not $GenerateOnly) { Copy-Item $good $ptxOut -Force; "restored the good olala_f32act.ptx" | Tee-Object -FilePath $results -Append }
"results: $results"

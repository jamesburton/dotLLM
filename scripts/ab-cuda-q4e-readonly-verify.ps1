# Issue #2291: same-session A/B of the CUDA qwen4exp read-only verify + replay (arm "ro") against the checkpoint + replay-forward rollback (arm "ckpt"), with plain decode
# (arm "plain", --no-mtp) as the reference, on a CUDA box (the RTX 3060 on `framework`). Arms are interleaved (A B C, then C B A, ...) with a cool-down between runs; each run is one
# `dotllm run` process (model load included in the process, not in the reported decode tok/s), greedy, MTP head attached, the K the model prefers.
#
# Before running on a shared box: hold the GPU lock (framework: ResourceLock `framework:GPU`) AND check `nvidia-smi --query-compute-apps=pid,name --format=csv` and
# `Get-Process testhost,llama-*,dotnet` for foreign users; this script refuses to start while any other process has the GPU.
#
# Correctness first (run these on the 3060 before reading any number):
#   dotnet test tests/DotLLM.Tests.Unit -c Release --filter "FullyQualifiedName~CudaQwen4ExpReadOnlyVerifyTests"
#   dotnet test tests/DotLLM.Tests.Unit -c Release --filter "FullyQualifiedName~CudaQwen4ExpMtpTests|FullyQualifiedName~CudaQwen4ExpSpeculationTests|FullyQualifiedName~CudaQwen4ExpPleDeviceTests"
#
# Usage:  pwsh scripts/ab-cuda-q4e-readonly-verify.ps1 -Model <Qwen4-35B-A3B ...-00001-of-0000N.gguf> -MtpHead <mtp-Qwen4-35B-A3B-Q8_0.gguf> [-Reps 3] [-Tokens 128] [-CooldownSeconds 90]

[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Model,
    [Parameter(Mandatory)] [string]$MtpHead,
    [int]$Reps = 3,
    [int]$Tokens = 128,
    [int]$CooldownSeconds = 90,
    [string]$Device = 'cuda',
    [string]$OutDir = "$env:TEMP/q4e-readonly-verify-ab",
    [string[]]$ExtraArgs = @()   # e.g. --gpu-layers / the CPU-expert-leg switches the 12 GB card needs for the 35B; identical for every arm
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$cli  = Join-Path $repo 'src/DotLLM.Cli/bin/Release/net10.0/DotLLM.Cli.exe'
if (-not (Test-Path $cli)) { throw "CLI not built: $cli  (dotnet build src/DotLLM.Cli -c Release)" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$prompts = @(
    'Write a C# method that merges two sorted lists of integers into one sorted list, with a short explanation.',
    'Explain, in plain language, why the sky is blue and why sunsets are red.',
    'List the steps to set up a Python virtual environment and install a package from a requirements file.',
    'Summarise the plot of Romeo and Juliet in five sentences.'
)

function Test-GpuBusy {
    $apps = & nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>$null
    return -not [string]::IsNullOrWhiteSpace(($apps | Out-String))
}

function Invoke-Arm([string]$arm, [string]$prompt, [string]$tag) {
    if (Test-GpuBusy) { throw "another process is using the GPU; refusing to run arm $arm (no lock, no timing)" }
    Remove-Item Env:DOTLLM_CUDA_Q4E_READONLY_VERIFY -ErrorAction SilentlyContinue
    Remove-Item Env:DOTLLM_MTP_ADAPTIVE -ErrorAction SilentlyContinue
    $env:DOTLLM_MTP_ADAPTIVE = '0'   # ungated: every arm that uses MTP keeps it on, so the verify path is what is compared
    $args = @('run', $Model, '--device', $Device, '--temp', '0', '-n', $Tokens, '-p', $prompt) + $ExtraArgs
    switch ($arm) {
        'ro'    { $args += @('--mtp-head', $MtpHead) }
        'ckpt'  { $env:DOTLLM_CUDA_Q4E_READONLY_VERIFY = '0'; $args += @('--mtp-head', $MtpHead) }
        'plain' { $args += @('--no-mtp') }
    }
    $log = Join-Path $OutDir "$tag-$arm.log"
    & $cli @args 2>&1 | Tee-Object -FilePath $log | Out-Null
    $text = Get-Content $log -Raw
    $m = [regex]::Matches($text, '([0-9]+(?:\.[0-9]+)?)\s*tok/s')
    $tps = if ($m.Count -gt 0) { [double]$m[$m.Count - 1].Groups[1].Value } else { [double]::NaN }
    # the generated text is everything before the stats footer; compare arms by a hash of the log minus timing lines
    $body = ($text -split "`n" | Where-Object { $_ -notmatch 'tok/s|ms|TTFT|load|\[dotLLM\]' }) -join "`n"
    $hash = [System.BitConverter]::ToString([System.Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($body))).Replace('-', '').Substring(0, 12)
    [pscustomobject]@{ Arm = $arm; Tps = $tps; TextHash = $hash; Log = $log }
}

$results = @()
for ($p = 0; $p -lt $prompts.Count; $p++) {
    for ($r = 0; $r -lt $Reps; $r++) {
        $order = if ($r % 2 -eq 0) { @('plain', 'ckpt', 'ro') } else { @('ro', 'ckpt', 'plain') }
        foreach ($arm in $order) {
            $res = Invoke-Arm $arm $prompts[$p] "p$p-r$r"
            $res | Add-Member -NotePropertyName Prompt -NotePropertyValue $p
            $res | Add-Member -NotePropertyName Rep -NotePropertyValue $r
            $results += $res
            Write-Host ("p{0} rep{1} {2,-5} {3,8:F2} tok/s  text {4}" -f $p, $r, $arm, $res.Tps, $res.TextHash)
            Start-Sleep -Seconds $CooldownSeconds   # the cards throttle after ~90 s of sustained decode; never time back-to-back runs
        }
    }
}

Write-Host "`n=== medians (range) per prompt, tok/s; identity = text hash equals the plain arm's ==="
foreach ($p in 0..($prompts.Count - 1)) {
    $plainHash = ($results | Where-Object { $_.Prompt -eq $p -and $_.Arm -eq 'plain' } | Select-Object -First 1).TextHash
    foreach ($arm in 'plain', 'ckpt', 'ro') {
        $v = $results | Where-Object { $_.Prompt -eq $p -and $_.Arm -eq $arm }
        $s = $v.Tps | Sort-Object
        $same = ($v | Where-Object { $_.TextHash -eq $plainHash }).Count
        Write-Host ("p{0} {1,-5} median {2,7:F2}  range {3:F2}-{4:F2}  text == plain in {5}/{6} runs" -f $p, $arm, $s[[int]($s.Count / 2)], $s[0], $s[-1], $same, $v.Count)
    }
}
Write-Host "logs: $OutDir"

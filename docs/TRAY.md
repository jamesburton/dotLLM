# Windows System Tray — dotLLM

The tray (`src/DotLLM.Tray`) makes dotLLM a background service you forget about rather than a
terminal you keep open. It is **a client**: every action is an HTTP call to the management API
from [#454](https://github.com/jamesburton/dotLLM/issues/454). It references neither
`DotLLM.Engine` nor `DotLLM.Server`, so an in-process privileged path is not merely discouraged —
it does not compile.

Windows only for v1. macOS/Linux trays, a chat UI in the tray (the Web UI already exists) and
multi-server management are deliberately out of scope.

## Layout

| Project | What it is |
|---|---|
| `src/DotLLM.Tray.Core` | `net10.0-windows` class library. Every decision the tray makes: the API client, the lifecycle state machine, the process runner, the job object, autostart, the update checker, the settings store. No UI. |
| `src/DotLLM.Tray` | `net10.0-windows` WinForms `WinExe`. Tray icon, menu, three dialogs. Thin. |
| `tests/DotLLM.Tray.Tests` | `net10.0-windows` xUnit. 105 tests over `Tray.Core`. |

The split exists so the behaviour is testable at all — see [Testing](#testing) for exactly which
parts are covered and which are manual-only.

All three set `EnableWindowsTargeting=true`, because `ci.yml` builds the whole solution on
`ubuntu-latest`. The tray suite is *built* there and *run* on Windows; `ci.yml` executes only
`tests/DotLLM.Tests.Unit`.

## Settled decisions

### 1. Packaging: self-contained, single-file, **not** trimmed, **not** AOT

`dotnet publish src/DotLLM.Tray -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true`

Why:

- **Self-contained, not framework-dependent.** The tray's entire premise is "install it and forget
  it". Framework-dependent means a user whose .NET 10 runtime is absent, or is removed by a later
  Windows servicing update, gets a tray that silently stops appearing at login — the failure mode
  that is hardest to diagnose precisely because the app is invisible by design.
- **Single file, because it makes the update story one file.** "Download the new archive, replace
  the exe" is something a user can do and undo. A loose-file layout makes a partial replacement
  possible, and a partially-updated app is worse than an out-of-date one.
- **Not Native AOT.** WinForms does not support AOT: designer serialization and control activation
  are reflection-driven, and the trim analyzer produces findings that cannot be fixed. This project
  therefore disables the trim analyzer it inherits from `src/Directory.Build.props`.
  `docs/AOT.md`'s argument against AOT — 10–40% slower CPU inference from losing Dynamic PGO —
  does not apply here (the tray does no inference), but the WinForms constraint decides it anyway.
- **It matches what the repo already ships.** `.github/workflows/release.yml` already publishes
  `DotLLM.Cli` as a self-contained single file per RID. The tray follows the same shape, so a
  release archive contains `dotllm.exe` and `dotllm-tray.exe` side by side — which is exactly the
  layout `DotLlmExecutableLocator`'s sibling probe expects.

The tray does **not** bundle the engine. It locates `dotllm.exe` as: a configured path → a sibling
of `Environment.ProcessPath` → `PATH`. (`Environment.ProcessPath`, not `Assembly.Location`, which
is empty in a single-file publish.)

### 2. Hosting: attach if one is running, otherwise spawn as a child — ownership is explicit

`ServerSupervisor.StartAsync` probes `GET /health` **before** launching anything.

- Something answers → **attach** (`RunningAttached`). No second process is spawned; spawning anyway
  would produce a process that fails to bind the port and dies, leaving a confusing corpse and a
  tray that believes it owns a server it does not. This is the same "refuse to start over a live
  server" check #454's own harness uses.
- Nothing answers → **spawn** (`RunningOwned`), always with `--allow-model-admin` and
  `--no-browser`.

Ownership is one-way and not negotiable: **the tray stops only what it started.** Stop and Restart
are greyed out for an attached server, with a tooltip saying why. The tray does not look up the
listening PID and kill it — that process may be a developer's `dotnet run`, and the tray has no
mandate over it.

**Orphan prevention is a kernel invariant, not a code path.** At startup the tray puts *itself*
into a job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Children started with `Process` inherit
job membership from `CreateProcess`, so one assignment covers every server the tray ever launches
and leaves no window in which a child exists outside the job — closing that window per-child would
need `CREATE_SUSPENDED`, which `ProcessStartInfo` cannot express. When the tray goes away by any
means, including `taskkill /F`, the kernel closes the last handle and reaps the job. Verified: see
[Testing](#testing).

If the OS refuses to create the job, the tray still works, still reaps its child on every ordinary
exit path, and **says so in the menu** ("⚠ Orphan protection unavailable on this machine") rather
than quietly losing the guarantee.

The converse — server dies, tray notices — is `IServerProcessHandle.Exited`, which moves the tray to
`Failed` instead of leaving a green icon over a dead backend.

### 3. Signing / SmartScreen: **unresolved — so the tray does not self-update**

There is no code-signing certificate in this project. `.github/workflows/release.yml` has no signing
step and no secret for one; every published archive is unsigned.

The consequence is concrete, not theoretical. An unsigned executable downloaded from the internet
carries the Mark of the Web, so SmartScreen shows "Windows protected your PC — unrecognized app"
and Defender may quarantine it. A tray that downloaded and swapped its own executable would
therefore (a) hand the user a binary Windows tells them not to run, and (b) risk a quarantine
*partway through the swap*, leaving a broken install with no tray left to repair it.

So v1 **checks, shows the changelog, and opens the release page**. It never downloads and never
applies. This is stated plainly rather than shipped as a staged-apply path that would be blocked in
practice.

What would change it, in order:

1. An OV or EV Authenticode certificate plus a signing step in `release.yml` (EV, or an OV cert with
   accumulated SmartScreen reputation, is what actually clears the prompt).
2. Publishing SHA-256 digests with the release assets, and verifying them before any swap.
3. Only then an updater that stages beside the running exe and renames on next start.

Step 2 now exists: every release carries `SHA256SUMS` and a build-provenance attestation
([PACKAGING.md](PACKAGING.md)), which is the integrity story available without a certificate.

The update check is also **opt-in** (`check_for_updates`, default `false`): the tray makes no
request to GitHub until the user turns it on.

**Which releases it reads (#724).** This fork's (`jamesburton/dotLLM`), not upstream's - upstream has been dark since
2026-07-30 and holds none of the fork's builds. Override with `update_repo` in the settings file (`owner/repo`) or the
`DOTLLM_UPDATE_REPO` environment variable (which wins); a malformed value falls back to the default rather than building a URL
from it. A dev build (`0.3.0-dev.N`) is itself a prerelease, so it follows the dev channel automatically; a stable build
ignores `-dev` releases unless `include_prereleases` is on.

## Server flags the tray passes (#1721)

Verified against `ServerLaunchSpecBuilder.BuildArguments` (`src/DotLLM.Tray.Core/Hosting/ServerLaunch.cs`) and
`TraySettings.ToLaunchOptions` (`src/DotLLM.Tray.Core/Config/TraySettings.cs`). When the tray *spawns* a server it runs
`dotllm serve` with exactly this command line, one argument per list entry (never a joined string):

```text
dotllm serve [<startup_model>] --host <host> --port <port> --allow-model-admin --no-browser
             [--device <device>] [--gpu-layers <n>] [--cache-type-k <t>] [--cache-type-v <t>]
```

| Flag | Source | Emitted |
|---|---|---|
| positional `<model>` | `tray.json` `startup_model` | only when set (otherwise the server starts bare) |
| `--host` | `host` (default `localhost`) | always |
| `--port` | `port` (default `8080`) | always |
| `--allow-model-admin` | none (not configurable) | always, so the tray's own write routes are not 403 |
| `--no-browser` | none (not configurable) | always, the tray owns "open the Web UI" |
| `--device` | `device` | only when set |
| `--gpu-layers` | `gpu_layers` | only when set |
| `--cache-type-k`, `--cache-type-v` | `cache_type_k`, `cache_type_v` | only when set |

Nothing else is passed. In particular the tray does **not** pass `--ctx-size`, `--keep-alive`, `--max-resident-models`,
`--resident-memory-budget`, `--chunk-cache`, `--api-key`, `--prompt-cache-*` or any sampling/repeat-guard flag: every other `serve` option
runs at its default for a tray-started server. `ServerLaunchOptions` has fields for `--keep-alive`, `--max-resident-models`,
`--resident-memory-budget` and verbatim `ExtraArguments`, and the builder renders them, but **`TraySettings.ToLaunchOptions` never sets them**,
so there is currently no way to reach them from `tray.json`; the keep-alive, resident-count and budget values are changed live through
`PUT /v1/settings` instead (see the tiers below). An *attached* server (one already running) keeps whatever flags its owner gave it.

The meaning, default and valid values of each flag are in [CLI.md](CLI.md) (`dotllm serve`).

## The three tiers of setting

Conflating these would be the most misleading thing the UI could do, so the Settings dialog
captions each group with when it applies.

| Tier | Where it lives | When it applies |
|---|---|---|
| **Live** — keep-alive default, max resident models, residency byte budget, idle sweep interval | server, via `PUT /v1/settings` | immediately; the response reports `applied`, `restart_required` and anything `evicted` |
| **Launch** — host, port, `dotllm.exe` path, startup model, initial device, GPU layers, KV cache types | `%APPDATA%\dotLLM\tray.json`, rendered into the child's command line | next time the tray starts a server |
| **Per load** — device, GPU layers, KV cache types, keep-alive override | `POST /v1/models/load` | that load |

`--allow-model-admin` is always emitted for a tray-owned server and is not configurable: without it
every write route answers 403 and the tray's own controls are dead buttons against a server it
started itself. An *attached* server's flags are not the tray's to choose, so when one was started
without the flag the live settings group goes read-only and shows the server's own explanation.

The device picker is populated from `GET /v1/devices` gated on **`servable`**, not `available`.
A backend can be present yet not servable (Vulkan without its `spv/` shader blobs, or no CUDA driver);
and offering it would produce a load that silently lands on the CPU.

## Autostart

Per-user `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`, never `HKLM` — an all-users entry
needs elevation, would start the tray for accounts that never asked, and could not be removed by the
user who enabled it. The `Run` key is also what Task Manager's Startup tab lists and can disable, so
the user has a way out that does not involve the tray.

- **Off until explicitly enabled.** A fresh install has *no entry*, not a disabled one.
- **The registry is the source of truth.** `IsEnabled()` reads the key on every menu open, never a
  cached flag — a removal from Task Manager must not make the menu lie.
- **The path is quoted unconditionally.** The default install location contains a space, and an
  unquoted path is both a startup failure and the classic unquoted-path hijack.
- **Disable deletes; it does not blank.** An empty `Run` value still lists in the Startup tab, so
  blanking would fail "cleanly removable".
- The manifest is `asInvoker`. The `Run` key does not launch elevated entries, and the tray needs
  nothing beyond `HKCU` and `%APPDATA%`.

## Stopping a server (#722)

The server has a gated `POST /v1/admin/shutdown` (needs `--allow-model-admin`): it answers `202` and then stops gracefully - the host drains
in-flight requests and `serve` disposes the models, like a Ctrl+C. `ServerSupervisor.StopAsync` uses it:

- **An owned child** is asked first and killed only if it does not exit within the grace period (8 s; an older server without the route also
  falls through to the kill). In-flight generations are no longer cut on a normal stop.
- **An attached server** is stopped only if it accepts the request. A server started without `--allow-model-admin` refuses, and the status says
  so; the tray still never looks up a pid and kills a process it does not own.
- Restart of an attached server therefore works when it accepts, and does nothing (no second server on top) when it refuses.

CLI: `dotllm stop --server [--url ...]`.

## Testing

### Variant dropdown in the pull dialog (#2105)

The Models window's pull bar has a **Variant** dropdown next to the repo and file boxes. It is repopulated from `GET /v1/models/variants?base=<repo>`
when the repo box loses focus; the first and selected entry is always **Stock (no variant)**, so a pull is stock unless a variant is picked. Choosing a
variant disables the file box (the index pins the file) and sends `{repo_id: <base>, variant, quant}` with no filename or revision; an entry with
flags (for example kelsey's `empty-greedy-replies`) shows its warning under the dropdown, and entries already on disk say "(downloaded)". The
resident, available and download lists gain a **Variant** column. The logic (choices, request building) lives in `PullVariantViewModel` in
`DotLLM.Tray.Core`, covered by `PullVariantViewModelTests`; the WinForms wiring on top of it is manual-only like the rest of the UI.

**Adapter variants (#2111).** An entry that is the stock base plus a LoRA adapter is labelled `<spec> - <quant>, base + LoRA <adapter repo> x<scale>, <adapter licence>`
in the dropdown; pulling it downloads the adapter and the stock base (the job completes when both match their pins). In the Models lists the Variant
column reads `abliterated:atomicchat-lora (+ LoRA)` for such a model, and its row in *Available locally* is not a file: **Load** sends the model id
(`TrayAvailableModel.LoadReference`), never the base file's path, because the path would load the stock model without the adapter. The adapter GGUF
itself is not listed.

### Automated (105 tests, `dotnet test tests/DotLLM.Tray.Tests`)

| Suite | Covers |
|---|---|
| `TrayContractTests` | every mirrored DTO round-tripped through the **real** source-generated `ServerJsonContext` (hence one test-only `InternalsVisibleTo` on `DotLLM.Server`) |
| `DotLlmApiClientTests` | routes, verbs, bodies, SSE frame parsing, the admin gate's 403 becoming an actionable message |
| `ServerSupervisorTests` | attach-vs-spawn, ownership, start timeout, child death, restart, event coalescing |
| `AutostartManagerTests` | the rules above, plus one real-registry round-trip under a throwaway value name |
| `ServerLaunchTests` | the exact `dotllm serve` command line, invariant number formatting, executable discovery |
| `UpdateCheckerTests` | SemVer/MinVer ordering, with the naive comparators as an explicit negative control |
| `TraySettingsStoreTests` | opt-in defaults, corrupt and partial files |

Per [#417](https://github.com/jamesburton/dotLLM/issues/417), discrimination is demonstrated. Each
suite's remarks record which mutants were applied and which died — **including one that survived**
(deleting the explicit `handle.Kill()` on the start-timeout path is redundant with the dispose that
follows; removing both reap paths is what turns the test red).

### Verified against a real server

A throwaway harness drove the real `DotLlmApiClient`, `ProcessServerProcessRunner` and
`ServerSupervisor` against a real `dotllm serve` on ports 18096–18099. Nothing below is mocked.

- **24/24, bare server** — spawn, attach-instead-of-spawn, refuse-to-stop-an-attached-server, every
  ungated GET, live `PUT /v1/settings` (including that a partial update leaves other fields alone),
  enable/disable round-trip visible in `disabled_models`, `not_resident` unload, 404 on an unknown
  pull job, stop, and the PID actually gone.
- **14/14, with a real model** (SmolLM-135M Q8_0 on CPU) — `POST /v1/models/load` with the
  per-load `device` and `keep_alive` overrides the Models dialog sends; `/ready` flipping to 200;
  `GET /v1/models` reporting the override (`keep_alive_seconds: 120`), a counting-down
  `expires_in_seconds` and a real `size_bytes`; a real SSE pull (3 frames then `[DONE]`) reporting
  hub-cache `blob_path` and a `model_path` hardlink; the job still listed afterwards (the
  re-attach path); and unload-all.
- **8/8, gate** — a server started *without* `--allow-model-admin`: `GET /v1/settings` ungated and
  reporting `model_admin_api_enabled: false`, and all five write routes refused with the flag named
  in the message.
- **Orphan guarantee** — a parent process holding the job object spawned a server (PID 34904), was
  hard-killed with `taskkill /F`, and the server was gone within 3 s with the port unreachable.
- **Published artifact** — the single-file publish produces one 51 MB `dotllm-tray.exe`; it
  launches, stays resident with no main window, and a second launch exits on the single-instance
  mutex.
- Confirmed on this machine: `cpu(available, servable)`, `cuda(unavailable)`,
  `vulkan(available, NOT servable)` — the exact shape the device picker must handle.

**Not verified.** The Linux CI build of the WinForms project is expected to work via
`EnableWindowsTargeting` but has not been run on a Linux host from here. Everything in the
[manual plan](#manual-only--the-ui) below is exactly that — manual.

### Manual only — the UI

Nothing below is automated. WinForms message pumps, shell notification icons and real user gestures
are not reachable from a unit test.

1. **First run.** Launch `dotllm-tray.exe` with no `tray.json` present. Grey icon, tooltip
   "Stopped". Right-click: Start enabled; Stop, Restart and Models disabled. Confirm
   `HKCU\...\Run` has **no** dotLLM value and no update check has occurred.
2. **Start.** Click Start. Icon goes amber then green; tooltip reads "Running (started by the
   tray) — no model loaded". Confirm exactly one new `dotllm` process, and a log file under
   `%LOCALAPPDATA%\dotLLM\tray\`.
3. **Attach.** Exit the tray (leaving the server running is not possible — see 8 — so instead start
   a server manually with `dotllm serve --allow-model-admin --no-browser`, then launch the tray).
   Icon should be **blue**, tooltip "Running (started elsewhere)", Stop and Restart **greyed** with
   the explanatory tooltip. Confirm no second `dotllm` process appeared.
4. **Web UI / copy URL.** Double-click the icon opens the browser at the base URL. "Copy base URL"
   puts it on the clipboard.
5. **Models.** Open Models. Resident list shows the loaded model with size and a counting-down
   "Auto-unload in"; a model with keep-alive −1 shows "never", not "0:00". Pick an available model,
   set the per-load device and a keep-alive of e.g. `60`, and Load; confirm the resident row shows
   keep-alive 60 rather than the server default. Confirm a non-numeric keep-alive is refused with a
   message instead of being sent. Disable the model and confirm the status line says it is still
   loaded and that the setting resets on restart. Unload it. Unload All.
6. **Pull.** Enter a small repo/file and Start download. Progress advances. **Close the Models
   window mid-download, reopen it, and confirm the job is still listed and still progressing** —
   disconnecting must not cancel. Then Cancel and confirm the `.incomplete` file survives.
7. **Settings.** Change keep-alive and press Apply; the status line names the applied field. Change
   the port, press OK, and confirm the tray re-points and stops the old owned child. Against a
   server started without `--allow-model-admin`, confirm the live group is read-only with the
   server's message. Confirm Vulkan appears in the device list on a machine with a Vulkan GPU and its shader blobs (and loads a model on it).
8. **Exit.** Exit from the menu. Icon disappears; the owned `dotllm` process is gone.
9. **Orphan, by hand.** Start a server from the tray, note its PID, then `taskkill /F /IM
   dotllm-tray.exe`. The server PID must be gone within a few seconds. (Automated equivalent
   verified above, but repeat it on any machine where the menu shows the orphan-protection warning.)
10. **Server dies underneath.** Start from the tray, then `taskkill /F` the `dotllm` process. The
    icon must go red and the menu must say the server exited unexpectedly.
11. **Autostart.** Tick "Start dotLLM at login". Confirm the `Run` value appears, quoted. Sign out
    and back in; the tray reappears. Untick it; confirm the value is **gone**, not empty, and that
    Task Manager's Startup tab no longer lists it.
12. **Update check.** Enable it in Settings, then "Check for updates". With a newer release
    published you get the changelog dialog with **no Install button** and "Open release page";
    otherwise a plain "up to date". Confirm that with the option off, no request to
    `api.github.com` is made.
13. **Second instance.** Launch the tray twice. The second exits silently; one icon only.
14. **DPI.** Move the tray between a 100% and a 150% display and confirm the icon stays crisp.

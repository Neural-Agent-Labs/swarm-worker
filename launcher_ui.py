"""NAL Worker — Interactive Console UI.

Cross-platform TUI with arrow-key menus, ANSI colors, and NAL branding.
Pure stdlib — no external dependencies (works before env is set up).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Platform key reading
# ---------------------------------------------------------------------------

IS_WIN = os.name == "nt"

# Force UTF-8 output on Windows
if IS_WIN:
    try:
        os.system("")  # Enable VT100 escape sequences
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if IS_WIN:
    import msvcrt

    def _read_key() -> str:
        """Read a single keypress on Windows."""
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):  # special key prefix
            ch2 = msvcrt.getwch()
            return {"H": "UP", "P": "DOWN", "M": "RIGHT", "K": "LEFT"}.get(ch2, "")
        if ch == "\r":
            return "ENTER"
        if ch == "\x1b":
            return "ESC"
        return ch.upper()
else:
    import termios
    import tty

    def _read_key() -> str:
        """Read a single keypress on Unix."""
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                seq = sys.stdin.read(2)
                return {"[A": "UP", "[B": "DOWN", "[C": "RIGHT", "[D": "LEFT"}.get(seq, "ESC")
            if ch in ("\r", "\n"):
                return "ENTER"
            if ch == "q":
                return "ESC"
            return ch.upper()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------------------------------------------------------------------------
# ANSI helpers
# ---------------------------------------------------------------------------

def _enable_ansi_win() -> None:
    """Enable ANSI escape sequences on Windows 10+."""
    if not IS_WIN:
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        # STD_OUTPUT_HANDLE = -11
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        kernel32.GetConsoleMode(handle, ctypes.byref(mode))
        # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


# Color codes
class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    # Brand colors
    CYAN    = "\033[36m"
    BLUE    = "\033[34m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    RED     = "\033[31m"
    MAGENTA = "\033[35m"
    WHITE   = "\033[37m"
    # Bright variants
    BCYAN   = "\033[96m"
    BBLUE   = "\033[94m"
    BGREEN  = "\033[92m"
    BYELLOW = "\033[93m"
    BRED    = "\033[91m"
    BWHITE  = "\033[97m"
    # Background
    BG_BLUE = "\033[44m"
    BG_CYAN = "\033[46m"


def clear() -> None:
    os.system("cls" if IS_WIN else "clear")


def W() -> int:
    """Terminal width (capped at 80 for layout consistency)."""
    try:
        return min(os.get_terminal_size().columns, 80)
    except OSError:
        return 80


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------

BOX_TL = "╔"
BOX_TR = "╗"
BOX_BL = "╚"
BOX_BR = "╝"
BOX_H  = "═"
BOX_V  = "║"
BOX_ML = "╠"
BOX_MR = "╣"
LINE_H = "─"
LINE_TL = "┌"
LINE_TR = "┐"
LINE_BL = "└"
LINE_BR = "┘"
LINE_V = "│"
BULLET = "●"
ARROW  = "►"
CHECK  = "✓"
CROSS  = "✗"


def box_line(text: str, w: int, color: str = C.CYAN) -> str:
    """Single line inside a box."""
    inner = w - 4  # 2 for borders + 2 padding
    padded = f" {text:<{inner}} "
    return f"{color}{BOX_V}{C.RESET}{padded}{color}{BOX_V}{C.RESET}"


def box_top(w: int, color: str = C.CYAN) -> str:
    return f"{color}{BOX_TL}{BOX_H * (w - 2)}{BOX_TR}{C.RESET}"


def box_bottom(w: int, color: str = C.CYAN) -> str:
    return f"{color}{BOX_BL}{BOX_H * (w - 2)}{BOX_BR}{C.RESET}"


def box_separator(w: int, color: str = C.CYAN) -> str:
    return f"{color}{BOX_ML}{BOX_H * (w - 2)}{BOX_MR}{C.RESET}"


def center(text: str, w: int) -> str:
    """Center text accounting for ANSI escape codes."""
    # Strip ANSI for length calculation
    import re
    clean = re.sub(r"\033\[[0-9;]*m", "", text)
    padding = max(0, (w - len(clean)) // 2)
    return " " * padding + text


# ---------------------------------------------------------------------------
# NAL Brand Art
# ---------------------------------------------------------------------------

LOGO = r"""
    ╔╗╔  ╔═╗  ╦
    ║║║  ╠═╣  ║
    ╝╚╝  ╩ ╩  ╩═╝
"""

LOGO_LINES = [
    f"{C.BCYAN}{C.BOLD}    ╔╗╔  ╔═╗  ╦{C.RESET}",
    f"{C.BCYAN}{C.BOLD}    ║║║  ╠═╣  ║{C.RESET}",
    f"{C.BCYAN}{C.BOLD}    ╝╚╝  ╩ ╩  ╩═╝{C.RESET}",
]

TAGLINE = f"{C.DIM}HIVE — Distributed GPU Inference  ·  SWARM Worker{C.RESET}"


def print_header() -> None:
    w = W()
    print()
    for line in LOGO_LINES:
        print(center(line, w))
    print(center(TAGLINE, w))
    print()


# ---------------------------------------------------------------------------
# System info gathering
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
ENGINE_DIR = ROOT / "Wan2GP"
WORKER_DIR = ROOT / ".worker"
VERSION_FILE = WORKER_DIR / "version.json"


def _get_gpu_info() -> tuple[str, str, str]:
    """Returns (gpu_name, vram, driver) for the card with the most VRAM.

    It used to say "Take first GPU line only", and did. On a two-card machine
    the status screen could name the smaller card while the engine loaded onto
    the larger one.
    """
    # Imported here, not at module scope: this file promises to be pure
    # stdlib and importable before the environment exists, and every other
    # `worker_agent` import in it sits after a `sys.path.insert(0, ROOT)`.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from worker_agent.gpu import best_gpu, vram_display

    gpu = best_gpu()
    if gpu is None:
        return ("Not detected", "?", "?")
    return (
        gpu.model or "Unknown",
        vram_display(gpu),
        gpu.driver_version or "?",
    )


def _gpu_for_provision() -> tuple[str, int]:
    """(name, vram_mb) for the hub.

    This used to take `_get_gpu_info()`'s display string and undo it --
    `int(vram.replace(" MiB", "")...)` -- to recover a number the probe had
    already computed. Two copies of that, and both silently provisioned a
    worker with 0 MB whenever the string was anything they did not expect.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from worker_agent.gpu import best_gpu

    gpu = best_gpu()
    return (gpu.model, gpu.vram_mb) if gpu else ("Not detected", 0)


def _get_version_info() -> dict:
    if VERSION_FILE.exists():
        import json
        with open(VERSION_FILE) as f:
            return json.load(f)
    return {}


def _is_installed() -> bool:
    return VERSION_FILE.exists() and (ENGINE_DIR / "wgp.py").exists()


def print_system_info() -> None:
    """Print system/GPU status panel."""
    w = W()
    gpu, vram, driver = _get_gpu_info()
    ver = _get_version_info()
    installed = _is_installed()

    print(box_top(w))
    print(box_line(f"{C.BOLD}System Info{C.RESET}", w))
    print(box_separator(w))

    # GPU
    gpu_color = C.BGREEN if gpu != "Not detected" else C.RED
    print(box_line(f"  GPU      {gpu_color}{gpu}{C.RESET}", w))
    print(box_line(f"  VRAM     {C.WHITE}{vram}{C.RESET}   Driver {C.WHITE}{driver}{C.RESET}", w))

    # Status
    print(box_separator(w))
    if installed:
        commit = ver.get("engine_commit", "?")[:8]
        updated = ver.get("updated_at", "?")[:10]
        print(box_line(
            f"  Status   {C.BGREEN}{CHECK} Installed{C.RESET}  "
            f"Engine {C.BCYAN}{commit}{C.RESET}  "
            f"Updated {C.DIM}{updated}{C.RESET}", w))
    else:
        print(box_line(f"  Status   {C.BYELLOW}{CROSS} Not installed{C.RESET}", w))

    # Models
    try:
        from model_manager import get_models_summary
        ms = get_models_summary()
        req_ok = ms["required_installed"] == ms["required_total"]
        req_color = C.BGREEN if req_ok else C.BYELLOW
        req_icon = CHECK if req_ok else CROSS
        print(box_line(
            f"  Models   {req_color}{req_icon} {ms['installed']}/{ms['total']}{C.RESET}"
            f"  Required {req_color}{ms['required_installed']}/{ms['required_total']}{C.RESET}"
            f"  {C.DIM}{ms['installed_size']}{C.RESET}", w))
    except Exception:
        pass

    print(box_bottom(w))
    print()


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------

class MenuItem:
    def __init__(self, key: str, label: str, desc: str, command: list[str],
                 available: bool = True, color: str = C.BCYAN):
        self.key = key
        self.label = label
        self.desc = desc
        self.command = command
        self.available = available
        self.color = color


def print_menu(items: list[MenuItem], selected: int) -> None:
    """Render the menu with the selected item highlighted."""
    print(f"  {C.DIM}Use {C.BWHITE}↑↓{C.RESET}{C.DIM} arrows to navigate, "
          f"{C.BWHITE}Enter{C.RESET}{C.DIM} to select, "
          f"{C.BWHITE}Esc{C.RESET}{C.DIM} to quit{C.RESET}")
    print()

    for i, item in enumerate(items):
        is_sel = i == selected
        if is_sel:
            prefix = f"  {C.BCYAN}{C.BOLD}{ARROW} "
            suffix = C.RESET
            label_color = C.BOLD + C.BWHITE
        else:
            prefix = "    "
            suffix = ""
            label_color = item.color if item.available else C.DIM

        avail = "" if item.available else f" {C.DIM}(install first){C.RESET}"
        print(f"{prefix}{label_color}{item.label}{C.RESET}{avail}{suffix}")

        if is_sel:
            # Show description for selected item
            print(f"      {C.DIM}{item.desc}{C.RESET}")
            print()
        else:
            print()


def run_menu(items: list[MenuItem]) -> MenuItem | None:
    """Interactive arrow-key menu. Returns selected item or None on ESC."""
    selected = 0

    while True:
        # Render
        clear()
        print_header()
        print_system_info()
        print_menu(items, selected)

        # Input
        key = _read_key()

        if key == "UP":
            selected = (selected - 1) % len(items)
        elif key == "DOWN":
            selected = (selected + 1) % len(items)
        elif key == "ENTER":
            item = items[selected]
            if item.available:
                return item
            # Flash unavailable
        elif key == "ESC" or key == "Q":
            return None


# ---------------------------------------------------------------------------
# Post-action screen
# ---------------------------------------------------------------------------

def print_running_banner(port: int = 8050) -> None:
    w = W()
    clear()
    print_header()
    print()
    print(box_top(w, C.BGREEN))
    print(box_line(f"{C.BGREEN}{C.BOLD}Worker is starting...{C.RESET}", w, C.BGREEN))
    print(box_separator(w, C.BGREEN))
    print(box_line(f"  Endpoint   {C.BWHITE}http://localhost:{port}{C.RESET}", w, C.BGREEN))
    print(box_line(f"  Health     {C.BWHITE}http://localhost:{port}/health{C.RESET}", w, C.BGREEN))
    print(box_line(f"  API Docs   {C.BWHITE}http://localhost:{port}/docs{C.RESET}", w, C.BGREEN))
    print(box_separator(w, C.BGREEN))
    print(box_line(f"  {C.DIM}Press Ctrl+C to stop{C.RESET}", w, C.BGREEN))
    print(box_bottom(w, C.BGREEN))
    print()


def print_action_header(title: str) -> None:
    w = W()
    print()
    print(f"  {C.BCYAN}{C.BOLD}{BOX_H * 3} {title} {BOX_H * (w - len(title) - 8)}{C.RESET}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _input_field(prompt: str, secret: bool = False) -> str:
    """Read a line of input with prompt. Uses masked input for secrets."""
    if secret:
        if IS_WIN:
            print(f"  {C.BCYAN}{prompt}: {C.RESET}", end="", flush=True)
            chars = []
            while True:
                ch = msvcrt.getwch()
                if ch in ("\r", "\n"):
                    print()
                    return "".join(chars)
                if ch == "\x08":  # backspace
                    if chars:
                        chars.pop()
                        print("\b \b", end="", flush=True)
                else:
                    chars.append(ch)
                    print("*", end="", flush=True)
        else:
            import getpass
            return getpass.getpass(f"  {C.BCYAN}{prompt}: {C.RESET}")
    else:
        return input(f"  {C.BCYAN}{prompt}: {C.RESET}").strip()


def _login_flow() -> bool:
    """Interactive login flow. Returns True on success."""
    clear()
    print_header()

    w = W()
    print(box_top(w, C.BCYAN))
    print(box_line(f"{C.BOLD}HIVE Login{C.RESET}", w, C.BCYAN))
    print(box_separator(w, C.BCYAN))
    print(box_line(f"  {C.DIM}Log in with your NAL account to join the SWARM{C.RESET}", w, C.BCYAN))
    print(box_bottom(w, C.BCYAN))
    print()

    email = _input_field("Email")
    if not email:
        print(f"\n  {C.BRED}Cancelled.{C.RESET}")
        return False

    password = _input_field("Password", secret=True)
    if not password:
        print(f"\n  {C.BRED}Cancelled.{C.RESET}")
        return False

    print(f"\n  {C.DIM}Logging in...{C.RESET}")

    try:
        sys.path.insert(0, str(ROOT))
        from worker_agent.auth import login, provision_worker
        from worker_agent.config import WorkerConfig, save_config

        # Login to NAL Users
        auth_info = login(email, password)
        print(f"  {C.BGREEN}{CHECK} Logged in as {auth_info['email']}{C.RESET}")

        # Get GPU info for provision
        gpu_name, vram_mb = _gpu_for_provision()

        # Get available models
        caps = ["t2v"]
        try:
            from model_manager import check_model_status, load_manifest
            models = load_manifest()
            caps = [m.id for m in models if check_model_status(m) == "ok"] or ["t2v"]
        except Exception:
            pass

        # Provision with Hub
        print(f"  {C.DIM}Provisioning worker...{C.RESET}")
        try:
            provision_worker(
                api_key=auth_info["api_key"],
                gpu_model=gpu_name,
                vram_mb=vram_mb,
                available_models=caps,
            )
            print(f"  {C.BGREEN}{CHECK} Worker provisioned{C.RESET}")
        except Exception:
            print(f"  {C.BYELLOW}! Hub offline, saved credentials (will provision on start){C.RESET}")

        # Save config
        cfg = WorkerConfig(
            api_key=auth_info["api_key"],
            user_id=auth_info["user_id"],
            email=auth_info["email"],
            worker_name=f"nal-worker-{auth_info['user_id']}-{gpu_name.replace(' ', '-').lower()}",
        )
        save_config(cfg)
        print(f"  {C.BGREEN}{CHECK} Configuration saved{C.RESET}")
        return True

    except Exception as e:
        print(f"\n  {C.BRED}{CROSS} Login failed: {e}{C.RESET}")
        return False


def _account_menu() -> None:
    """NAL NET account management submenu."""
    sys.path.insert(0, str(ROOT))
    from worker_agent.config import CONFIG_FILE, load_config

    while True:
        clear()
        print_header()
        cfg = load_config()

        w = W()
        print(box_top(w, C.BCYAN))
        print(box_line(f"{C.BOLD}HIVE Account{C.RESET}", w, C.BCYAN))
        print(box_separator(w, C.BCYAN))

        if cfg and cfg.is_authenticated:
            print(box_line(f"  Status      {C.BGREEN}{CHECK} Logged in{C.RESET}", w, C.BCYAN))
            print(box_line(f"  Email       {C.BWHITE}{cfg.email}{C.RESET}", w, C.BCYAN))
            print(box_line(f"  User ID     {C.BWHITE}{cfg.user_id}{C.RESET}", w, C.BCYAN))
            prov = f"{C.BGREEN}{CHECK} Yes{C.RESET}" if cfg.is_provisioned else f"{C.BYELLOW}{CROSS} Pending{C.RESET}"
            print(box_line(f"  Provisioned {prov}", w, C.BCYAN))
        else:
            print(box_line(f"  Status      {C.BYELLOW}{CROSS} Not logged in{C.RESET}", w, C.BCYAN))

        print(box_bottom(w, C.BCYAN))
        print()

        items = []
        if cfg and cfg.is_authenticated:
            items.append(MenuItem("logout", "Logout", "Remove saved credentials", [], color=C.BRED))
            items.append(MenuItem("reprovision", "Re-provision", "Re-register worker with Hub", [], color=C.BCYAN))
        else:
            items.append(MenuItem("login", "Login", "Log in with your NAL account", [], color=C.BGREEN))

        items.append(MenuItem("back", "Back to main menu", "", [], color=C.DIM))

        choice = run_menu(items)
        if choice is None or choice.key == "back":
            return

        if choice.key == "login":
            if _login_flow():
                print(f"\n  {C.BGREEN}Login successful!{C.RESET}")
            print(f"\n  {C.DIM}Press any key to continue...{C.RESET}")
            _read_key()

        elif choice.key == "logout":
            if CONFIG_FILE.exists():
                CONFIG_FILE.unlink()
            print(f"\n  {C.BGREEN}Logged out.{C.RESET}")
            print(f"\n  {C.DIM}Press any key to continue...{C.RESET}")
            _read_key()

        elif choice.key == "reprovision":
            clear()
            print_header()
            print(f"  {C.DIM}Re-provisioning...{C.RESET}")
            try:
                from worker_agent.auth import provision_worker
                from worker_agent.config import save_config
                gpu_name, vram_mb = _gpu_for_provision()
                prov = provision_worker(
                    api_key=cfg.api_key, gpu_model=gpu_name,
                    vram_mb=vram_mb, available_models=[],
                )
                # Hub URL may be returned by provision response
                if prov.get("hub_url"):
                    cfg.hub_url = prov["hub_url"]
                save_config(cfg)
                print(f"  {C.BGREEN}{CHECK} Re-provisioned successfully{C.RESET}")
            except Exception as e:
                print(f"  {C.BRED}{CROSS} Failed: {e}{C.RESET}")
            print(f"\n  {C.DIM}Press any key to continue...{C.RESET}")
            _read_key()


def _runtimes_submenu() -> None:
    """Manage installed runtimes (wan2gp, ollama, etc.)."""
    sys.path.insert(0, str(ROOT))

    while True:
        clear()
        print_header()

        w = W()
        print(box_top(w, C.BCYAN))
        print(box_line(f"{C.BOLD}Runtime Management{C.RESET}", w, C.BCYAN))
        print(box_separator(w, C.BCYAN))

        # Discover runtimes
        try:
            from runtimes.registry import discover_runtimes
            registry = discover_runtimes()
            runtimes = registry.all()
        except Exception:
            runtimes = []

        for rt in runtimes:
            if rt.enabled:
                status = f"{C.BGREEN}{CHECK} Active{C.RESET}"
                caps = f"{C.DIM}{', '.join(rt.capabilities[:3])}{C.RESET}" if rt.capabilities else ""
            elif rt.installed:
                status = f"{C.BYELLOW}Installed (not running){C.RESET}"
                caps = ""
            else:
                status = f"{C.DIM}Not installed{C.RESET}"
                caps = ""
            print(box_line(f"  {C.BWHITE}{rt.name}{C.RESET}  {status}  {caps}", w, C.BCYAN))

        if not runtimes:
            print(box_line(f"  {C.DIM}No runtimes discovered{C.RESET}", w, C.BCYAN))

        print(box_bottom(w, C.BCYAN))
        print()

        items = []

        # Check if Ollama needs install
        try:
            from runtimes.ollama_runtime import install_ollama, pull_model
            from runtimes.ollama_runtime import is_installed as ollama_installed
            if not ollama_installed():
                items.append(MenuItem("install_ollama", "Install Ollama",
                    "Download and install Ollama for LLM inference", [], color=C.BYELLOW))
            else:
                items.append(MenuItem("pull_model", "Pull Ollama Model",
                    "Download a new LLM model (e.g. llama3, mistral, codellama)", [], color=C.BCYAN))
        except Exception:
            pass

        items.append(MenuItem("back", "Back to main menu", "", [], color=C.DIM))

        choice = run_menu(items)
        if choice is None or choice.key == "back":
            return

        if choice.key == "install_ollama":
            clear()
            print_header()
            print(f"\n  {C.BOLD}Installing Ollama...{C.RESET}")
            print(f"  {C.DIM}This may take a moment...{C.RESET}\n")
            try:
                from runtimes.ollama_runtime import install_ollama
                if install_ollama():
                    print(f"\n  {C.BGREEN}{CHECK} Ollama installed successfully!{C.RESET}")
                    print(f"  {C.DIM}Now pull a model: select 'Pull Ollama Model'{C.RESET}")
                else:
                    print(f"\n  {C.BRED}{CROSS} Installation failed{C.RESET}")
            except Exception as e:
                print(f"\n  {C.BRED}{CROSS} Error: {e}{C.RESET}")
            print(f"\n  {C.DIM}Press any key to continue...{C.RESET}")
            _read_key()

        elif choice.key == "pull_model":
            clear()
            print_header()
            model_name = _input_field("Model name (e.g. llama3, mistral, codellama)")
            if model_name:
                print(f"\n  {C.DIM}Pulling {model_name}... (this may take a while){C.RESET}\n")
                try:
                    from runtimes.ollama_runtime import pull_model
                    if pull_model(model_name):
                        print(f"\n  {C.BGREEN}{CHECK} {model_name} pulled successfully!{C.RESET}")
                    else:
                        print(f"\n  {C.BRED}{CROSS} Failed to pull {model_name}{C.RESET}")
                except Exception as e:
                    print(f"\n  {C.BRED}{CROSS} Error: {e}{C.RESET}")
            print(f"\n  {C.DIM}Press any key to continue...{C.RESET}")
            _read_key()


def build_menu() -> list[MenuItem]:
    installed = _is_installed()

    # Check NAL NET login status
    nal_configured = False
    nal_email = ""
    try:
        sys.path.insert(0, str(ROOT))
        from worker_agent.config import load_config
        cfg = load_config()
        if cfg and cfg.is_authenticated:
            nal_configured = True
            nal_email = cfg.email
    except Exception:
        pass

    # Discover runtimes
    runtime_names = []
    try:
        sys.path.insert(0, str(ROOT))
        from runtimes.registry import discover_runtimes
        reg = discover_runtimes()
        enabled = reg.enabled()
        runtime_names = [r.id for r in enabled]
    except Exception:
        pass

    items = []

    # Primary action: Start & Earn (only if logged in)
    if nal_configured:
        rt_info = f" [{', '.join(runtime_names)}]" if runtime_names else ""
        items.append(MenuItem(
            "start_earn", f"Start & Earn ({nal_email}){rt_info}",
            "Launch worker + join NAL NET marketplace and start earning credits",
            ["start-earn"],
            available=installed, color=C.BGREEN,
        ))

    items.extend([
        MenuItem(
            "start", "Start Local Only",
            "Launch wan2gp service for local use (no NAL NET)",
            ["start"],
            available=installed, color=C.GREEN,
        ),
        MenuItem(
            "install", "Install / Reinstall",
            "Detect GPU, install PyTorch + CUDA + dependencies",
            ["install"],
            color=C.BYELLOW,
        ),
        MenuItem(
            "update", "Update Engine",
            "Pull latest Wan2GP + install new dependencies (with rollback)",
            ["update"],
            available=installed, color=C.BCYAN,
        ),
        MenuItem(
            "models", "Manage Models",
            "Download, verify and manage AI model weights from R2",
            [],
            available=installed, color=C.MAGENTA,
        ),
        MenuItem(
            "runtimes", "Manage Runtimes",
            "Install, configure Ollama and other inference runtimes",
            [],
            color=C.BCYAN,
        ),
        MenuItem(
            "account", "HIVE Account",
            "Login, logout, account status" + (f" — {C.BGREEN}{nal_email}{C.RESET}" if nal_configured else ""),
            [],
            color=C.BWHITE,
        ),
        MenuItem(
            "status", "Status",
            "GPU, environment, version info",
            ["status"],
            color=C.WHITE,
        ),
        MenuItem(
            "rollback", "Rollback",
            "Restore previous working version from snapshot",
            ["rollback"],
            available=installed and (WORKER_DIR / "snapshots").exists(),
            color=C.BRED,
        ),
    ])

    return items


def run_launcher_command(args: list[str]) -> None:
    """Execute launcher.py with given args, keeping the console visible."""
    py = sys.executable
    launcher = str(ROOT / "launcher.py")
    cmd = [py, launcher] + args

    print_action_header(" ".join(args).upper())

    # For 'start' command, show the running banner
    if args and args[0] == "start":
        port = 8050
        if "--port" in args:
            idx = args.index("--port")
            if idx + 1 < len(args):
                port = int(args[idx + 1])
        print_running_banner(port)

    try:
        subprocess.run(cmd, cwd=ROOT)
    except KeyboardInterrupt:
        print(f"\n\n  {C.BYELLOW}Worker stopped.{C.RESET}\n")


def _models_submenu() -> None:
    """Interactive model management submenu."""
    from model_manager import (
        check_model_status,
        download_all,
        download_model,
        download_required,
        load_manifest,
        print_models_status,
        verify_all,
    )

    while True:
        clear()
        print_header()

        # Show model status table
        print_models_status()

        # Submenu
        models = load_manifest()
        missing = [m for m in models if check_model_status(m) != "ok"]
        req_missing = [m for m in models if m.required and check_model_status(m) != "ok"]

        items = []
        if req_missing:
            items.append(MenuItem(
                "dl_req", f"Download required ({len(req_missing)} models)",
                "Download only essential models for basic video generation",
                [], color=C.BYELLOW,
            ))
        if missing:
            items.append(MenuItem(
                "dl_all", f"Download all ({len(missing)} missing)",
                "Download all available models (generation + vision + inpaint + segmentation)",
                [], color=C.BCYAN,
            ))

        # Per-model download options for missing ones
        for m in missing:
            items.append(MenuItem(
                f"dl_{m.id}", f"  {m.name} ({m.size_human})",
                m.description,
                [], color=C.WHITE,
            ))

        items.append(MenuItem(
            "verify", "Verify all models",
            "Check integrity of all downloaded model files",
            [], color=C.BWHITE,
        ))
        items.append(MenuItem(
            "back", "Back to main menu",
            "", [], color=C.DIM,
        ))

        if not items:
            print(f"  {C.BGREEN}All models installed!{C.RESET}")
            print(f"\n  {C.DIM}Press any key to return...{C.RESET}")
            _read_key()
            return

        choice = run_menu(items)
        if choice is None or choice.key == "back":
            return

        clear()
        print_header()

        if choice.key == "dl_req":
            download_required()
        elif choice.key == "dl_all":
            download_all()
        elif choice.key == "verify":
            results = verify_all()
            print(f"\n  {C.BOLD}Verification Results{C.RESET}")
            for mid, status in results.items():
                icon = f"{C.BGREEN}✓{C.RESET}" if status == "ok" else f"{C.BRED}✗{C.RESET}"
                print(f"    {icon} {mid}: {status}")
        elif choice.key.startswith("dl_"):
            model_id = choice.key[3:]
            model = next((m for m in models if m.id == model_id), None)
            if model:
                download_model(model)

        print(f"\n  {C.DIM}Press any key to continue...{C.RESET}")
        _read_key()


def main() -> None:
    _enable_ansi_win()

    # If CLI args passed, forward directly to launcher.py
    if len(sys.argv) > 1:
        run_launcher_command(sys.argv[1:])
        return

    # Interactive mode
    while True:
        items = build_menu()  # Rebuild each loop (status may change)
        choice = run_menu(items)

        if choice is None:
            clear()
            print(f"\n  {C.DIM}Goodbye!{C.RESET}\n")
            break

        if choice.key == "models":
            _models_submenu()
            continue

        if choice.key == "runtimes":
            _runtimes_submenu()
            continue

        if choice.key == "account":
            _account_menu()
            continue

        if choice.key == "start_earn":
            # Validate required models before starting
            try:
                sys.path.insert(0, str(ROOT))
                from model_manager import check_model_status, load_manifest
                models = load_manifest()
                req_missing = [m for m in models if m.required and check_model_status(m) != "ok"]
                if req_missing:
                    clear()
                    print_header()
                    print(f"\n  {C.BYELLOW}Required models not downloaded:{C.RESET}")
                    for m in req_missing:
                        print(f"    {C.WHITE}- {m.name} ({m.size_human}){C.RESET}")
                    print(f"\n  {C.DIM}Redirecting to model manager...{C.RESET}")
                    print(f"\n  {C.DIM}Press any key to continue...{C.RESET}")
                    _read_key()
                    _models_submenu()
                    continue
            except Exception:
                pass

            clear()
            print_header()
            run_launcher_command(choice.command)
            print(f"\n  {C.DIM}Press any key to return to menu...{C.RESET}")
            _read_key()
            continue

        if choice.key in ("status", "rollback"):
            clear()
            print_header()
            run_launcher_command(choice.command)
            print(f"\n  {C.DIM}Press any key to return to menu...{C.RESET}")
            _read_key()
            continue

        # For install/update/start — run and return
        clear()
        print_header()
        run_launcher_command(choice.command)
        print(f"\n  {C.DIM}Press any key to return to menu...{C.RESET}")
        _read_key()


if __name__ == "__main__":
    main()

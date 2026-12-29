"""Build the Windows UI Automation bridge with the inbox .NET compiler."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def build():
    framework = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319"
    target = ROOT / "build/ScreenReader.exe"
    target.parent.mkdir(exist_ok=True)
    source = ROOT / "native/ScreenReader.cs"
    refs = ["/reference:" + str(framework / "WPF" / (lib + ".dll"))
            for lib in ("WindowsBase", "UIAutomationClient", "UIAutomationTypes")]
    subprocess.run([str(framework / "csc.exe"), "/nologo", "/optimize+", "/platform:x64",
                    "/reference:System.Web.Extensions.dll", "/reference:Microsoft.CSharp.dll", *refs, "/out:" + str(target), str(source)],
                   check=True, timeout=50)
    return target


if __name__ == "__main__":
    build()

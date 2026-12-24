import os
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


class H3Build(build_py):
    def run(self):
        super().run()
        root = Path(self.build_lib) / "hcu_sglang/multimodal_gen"
        src = root / "csrc"
        out = root / "_gfx938"
        out.mkdir(exist_ok=True)
        subprocess.check_call(["hipcc", "-O3", "--offload-arch=gfx938", "-shared", "-fPIC", src / "minimax_h3_qknorm_rope.hip", "-o", out / "qk.so"])


class PlatformDistribution(Distribution):
    def has_ext_modules(self):
        return True


if os.environ.get("HCU_BUILD_H3_GFX938") == "1":
    setup(distclass=PlatformDistribution, cmdclass={"build_py": H3Build})
else:
    setup()

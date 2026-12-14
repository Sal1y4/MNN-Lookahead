"""Build static MNN then link a standalone CPU benchmark. No edits to global SDK settings."""
import argparse
import os
from pathlib import Path
import subprocess as sp
import shutil
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
REV="052fca7c26dc63138d83aabf77a94a99e4f4f4ae"
SRC=ROOT/"vendor"/"MNN"
WIN=os.name=="nt"


def run(*args,cwd=ROOT):
    print("+",*args,flush=True)
    sp.run(list(map(str,args)),cwd=cwd,check=True)


def prepare():
    if not SRC.exists():
        SRC.parent.mkdir(exist_ok=True)
        run("git","init",SRC)
    run("git","config","core.autocrlf","false",cwd=SRC)
    rev=sp.run(["git","rev-parse","HEAD"],cwd=SRC,text=True,capture_output=True).stdout.strip()
    if rev!=REV:
        if rev not in ("","HEAD"):
            raise ValueError(f"Use a new checkout. Expected {REV}, got {rev}")
        run("git","fetch","--depth=1","https://github.com/alibaba/MNN.git",REV,cwd=SRC)
        run("git","checkout","-b","feature/lookahead-gate",REV,cwd=SRC)
    # Never overwrite unrecorded edits in the disposable upstream checkout.
    target=SRC/"transformers/llm/engine/src/speculative_decoding"
    stamp=SRC/".git"/"lookahead-sync.json"
    files=("lookahead.cpp","ngram.hpp","lookahead_gate.hpp")
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
    prior=json.loads(stamp.read_text()) if stamp.exists() else {}
    base=not sp.run(["git","diff","--quiet"],cwd=SRC,stderr=sp.DEVNULL).returncode
    next_hash={name:digest(ROOT/"runtime"/name) for name in files}
    for name in files:
        if not next_hash[name]:
            raise ValueError(f"Missing runtime/{name}")
        if not base and digest(target/name) not in (prior.get(name),next_hash[name]):
            raise ValueError(f"Preserve edits in {target/name} before syncing runtime/")
    for name in files:
        if digest(target/name)!=next_hash[name]:
            shutil.copyfile(ROOT/"runtime"/name,target/name)
    stamp.write_text(json.dumps(next_hash))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--ndk",type=Path,help="NDK r27d for Android ARM64, otherwise desktop")
    p.add_argument("-j",default=6,type=int)
    p.add_argument("--prepare",action="store_true",help="fetch and patch sources only")
    a=p.parse_args()
    prepare()
    if a.prepare:
        return
    out=ROOT/"build"
    out.mkdir(exist_ok=True)
    target="android" if a.ndk else "host"
    obj=out/target
    cxx=os.environ.get("CXX","clang++" if WIN else "c++")
    opts=["-DCMAKE_BUILD_TYPE=Release","-DMNN_BUILD_LLM=ON","-DMNN_LLM_SUPPORT_SPECULATIVE_DECODING=ON",
          "-DMNN_SEP_BUILD=OFF","-DMNN_BUILD_SHARED_LIBS=OFF","-DMNN_BUILD_TOOLS=OFF",
          "-DLLM_SUPPORT_HTTP_RESOURCE=OFF","-DMNN_AVX512=OFF"]
    flags=[]
    libs=["-lpthread"]
    exe="lookahead_bench"
    if a.ndk:
        ndk=a.ndk.resolve()
        tag={"win32":"windows","darwin":"darwin","linux":"linux"}[sys.platform]+"-x86_64"
        cxx=ndk/"toolchains/llvm/prebuilt"/tag/"bin"/("clang++.exe" if WIN else "clang++")
        opts.extend(["-DANDROID_ABI=arm64-v8a","-DANDROID_PLATFORM=android-24","-DANDROID_STL=c++_static",
                     "-DMNN_BUILD_FOR_ANDROID_COMMAND=ON","-DMNN_ARM82=ON",
                     "-DCMAKE_TOOLCHAIN_FILE="+str(ndk/"build/cmake/android.toolchain.cmake")])
        # Keep function symbols for crash reports, omit bulky NDK debug sections on the phone.
        flags=["--target=aarch64-linux-android24","-static-libstdc++","-Wl,--strip-debug"]
        libs=["-llog","-landroid","-ldl","-latomic","-lm","-Wl,-z,max-page-size=16384"]
        exe+="-arm64"
    elif WIN:
        opts.extend(["-DCMAKE_C_COMPILER=clang","-DCMAKE_CXX_COMPILER="+cxx])
        libs.extend(["-lpsapi","-static"])
        exe+=".exe"
    elif sys.platform=="linux":
        libs.extend(["-ldl","-lm"])
    run("cmake","-S",SRC,"-B",obj,"-G","Ninja",*opts)
    run("cmake","--build",obj,"--target","MNN","--parallel",a.j)
    archive=[obj/"libMNN.a"]
    if not a.ndk and sys.platform=="linux":
        # Match the upstream Linux static-link rule, including operator registration objects.
        archive=["-Wl,--whole-archive",*archive,"-lpthread","-Wl,--no-whole-archive"]
        libs=["-ldl","-lm"]
    run(cxx,*flags,"-std=c++11","-O3","-fno-exceptions","-fno-rtti","-I",SRC/"include",
        "-I",SRC/"transformers/llm/engine/include",ROOT/"bench/lookahead_bench.cpp",
        *archive,*libs,"-o",out/exe)
    if not a.ndk:
        test=out/("gate.exe" if WIN else "gate")
        run(cxx,"-std=c++11","-I",SRC/"transformers/llm/engine/src/speculative_decoding",
            ROOT/"tests/gate.cpp","-o",test,*(["-static"] if WIN else []))
        run(test,cwd=out)


if __name__=="__main__":
    main()

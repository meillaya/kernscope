{
  description = "kin — a GPU kernel verifier that runs without a GPU";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      inherit (nixpkgs) lib;
      # CUDA redistributables are unfree (NVIDIA EULA); ROCm pulls the same
      # config path. The flake is the product's build recipe, so the licence
      # opt-in lives here rather than in the user's environment.
      forAll = f: lib.genAttrs systems
        (s: f (import nixpkgs { system = s; config.allowUnfree = true; }));
      version = "1.0.0";

      mkKin = pkgs:
        let
          llvm = pkgs.llvmPackages_21;
          # Runtime toolchain: kin shells out to clang to build IR, so the
          # CUDA headers (cudart + CCCL + cuBLAS) and ROCm (clr + device
          # bitcode) ship with the wrapper.
          cuda = pkgs.cudaPackages_12_6;
          rocm = pkgs.rocmPackages;
        in
        llvm.stdenv.mkDerivation {
          pname = "kin";
          inherit version;
          src = self;

          nativeBuildInputs = [
            pkgs.cmake pkgs.ninja pkgs.python3
            llvm.llvm llvm.clang pkgs.gtest pkgs.makeWrapper
            cuda.cuda_cudart cuda.cuda_cccl cuda.cuda_nvcc rocm.clr
            rocm.rocm-device-libs
          ];
          buildInputs = [ llvm.llvm pkgs.gtest ];

          cmakeFlags = [
            "-DLLVM_DIR=${llvm.llvm.dev}/lib/cmake/llvm"
            "-DLLVM_EXTERNAL_LIT=${pkgs.python3Packages.lit}/bin/lit"
          ];

          # The verifier-only build root has no install() rules; the single
          # artifact is bin/kin.
          installPhase = ''
            runHook preInstall
            mkdir -p $out/bin
            cp bin/kin $out/bin/kin
            runHook postInstall
          '';

          doCheck = false;
          checkPhase = ''
            runHook preCheck
            # kin calls the UNWRAPPED clang on purpose (the nix wrapper's
            # host-only flags break the nvptx target), so the wrapper's
            # injected libstdc++ search path is not there: supply it.
            _cxx="$(ls -d ${pkgs.gcc.cc}/include/c++/*/ | head -1)"
            export CPLUS_INCLUDE_PATH="$_cxx:''${_cxx}x86_64-unknown-linux-gnu"
            export CPATH="${pkgs.glibc.dev}/include:''${CPATH:-}"
            export CUDA_HOME=${cuda.cuda_cudart}
            export CUDA_PATH=$CUDA_HOME
            export ROCM_DEVICE_LIB_PATH=${rocm.rocm-device-libs}/amdgcn/bitcode
            ctest --output-on-failure
            runHook postCheck
          '';

          postFixup = ''
            # kin calls the UNWRAPPED clang on purpose (the nix cc-wrapper
            # injects host-only flags the nvptx target rejects), so the
            # implicit -isystem entries the wrapper would add are missing:
            # supply the C++ and libc search paths explicitly.
            _cxx="$(ls -d ${pkgs.gcc.cc}/include/c++/*/ | head -1)"
            _cxx_arch="''${_cxx}x86_64-unknown-linux-gnu"
            wrapProgram $out/bin/kin \
              --set-default KIN_CLANG_ARGS "-isystem $_cxx -isystem $_cxx_arch -isystem ${pkgs.glibc.dev}/include" \
              --prefix PATH : ${pkgs.lib.makeBinPath [ llvm.clang cuda.cuda_nvcc rocm.clr ]} \
              --set-default CUDA_HOME ${cuda.cuda_cudart} \
              --set-default CUDA_PATH ${cuda.cuda_cudart} \
              --set-default ROCM_DEVICE_LIB_PATH ${rocm.rocm-device-libs}/amdgcn/bitcode
          '';

          meta = {
            description = "Prove GPU kernel memory defects without a GPU";
            license = pkgs.lib.licenses.asl20;
            platforms = systems;
            mainProgram = "kin";
          };
        };
    in
    {
      packages = forAll (pkgs:
        let kin = mkKin pkgs;
        in {
          inherit kin;
          default = kin;

          # docker run --rm ghcr.io/meillaya/kin selftest
          # Entrypoint, not Cmd: `docker run IMAGE selftest` must append the
          # subcommand to kin, not replace it.
          container = pkgs.dockerTools.buildLayeredImage {
            name = "kin";
            tag = version;
            contents = [ kin pkgs.bashInteractive pkgs.coreutils pkgs.cacert ];
            # A minimal image has no /tmp; ingestion and selftest both stage
            # files there.
            extraCommands = ''
              mkdir -p tmp work
              chmod 1777 tmp
            '';
            config = {
              Entrypoint = [ "/bin/kin" ];
              Cmd = [ "checks" ];
              WorkingDir = "/work";
            };
          };
        });

      devShells = forAll (pkgs:
        let
          llvm = pkgs.llvmPackages_21;
          cuda = pkgs.cudaPackages_12_6;
          rocm = pkgs.rocmPackages;
        in {
          default = pkgs.mkShell {
            packages = [
              pkgs.cmake pkgs.ninja pkgs.python3 pkgs.python3Packages.lit
              llvm.llvm llvm.clang pkgs.gtest
              cuda.cuda_cudart cuda.cuda_cccl cuda.cuda_nvcc
              rocm.clr rocm.rocm-device-libs
            ];
            shellHook = ''
              export LLVM_DIR=$(llvm-config --cmakedir)
              export LLVM_EXTERNAL_LIT=$(command -v lit)
              export CUDA_HOME=${cuda.cuda_cudart}
              export CUDA_PATH=$CUDA_HOME
              export ROCM_DEVICE_LIB_PATH=${rocm.rocm-device-libs}/amdgcn/bitcode
              echo "kin dev shell: cmake -B build -G Ninja -DLLVM_DIR=\$LLVM_DIR && cmake --build build"
            '';
          };
        });

      apps = forAll (pkgs: {
        default = {
          type = "app";
          program = "${self.packages.${pkgs.stdenv.hostPlatform.system}.kin}/bin/kin";
        };
      });
    };
}

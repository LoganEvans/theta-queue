# FILENAME: package.nix
{
  lib,
  llvmPackages_23,
  cmake,
  pkg-config,
  linuxHeaders,
  theta-cmake ? null,
  withTests ? false,
  withBenchmarks ? false,
  abseil-cpp ? null,
  boost ? null,
  fmt ? null,
  folly ? null,
  gbenchmark ? null,
  glog ? null,
  gtest ? null,
  src,
}:
llvmPackages_23.stdenv.mkDerivation {
  inherit src;
  pname = "theta-queue";
  version = "0.1.0";

  outputs = [ "out" ];

  buildInputs =
    lib.optionals llvmPackages_23.stdenv.hostPlatform.isLinux [ linuxHeaders ]
    ++ lib.optionals withTests (builtins.filter (x: x != null) [ gtest ])
    ++ lib.optionals withBenchmarks (
      builtins.filter (x: x != null) [
        abseil-cpp
        boost
        fmt
        folly
        gbenchmark
        glog
      ]
    );

  propagatedBuildInputs = builtins.filter (x: x != null) [ theta-cmake ];

  nativeBuildInputs = [
    cmake
    pkg-config
  ]
  ++ lib.optionals (withTests || withBenchmarks) [
    llvmPackages_23.clang-tools
  ];

  cmakeFlags = lib.optionals (!withTests) [
    "-DBUILD_TESTING=OFF"
  ];

  dontStrip = true;
  cmakeBuildType = "Release";
  separateDebugInfo = true;

  doCheck = false;
  env = {
    BUILD_BENCHMARK = "OFF";
  };
}

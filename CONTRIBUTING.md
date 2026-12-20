# Contributing

Thanks for your interest in inverenza-z! Issues and pull requests are welcome, in English or Italian.

## Before you start

- Open an issue first for anything bigger than a small fix, so we can agree on the approach.
- The project deliberately has **no external dependencies** (no NuGet packages, no native libraries besides the GPU
  driver). Please keep it that way.
- Existing behaviour must not change unless that is the point of the change: add new options instead of altering
  existing ones.

## Build and test

```
build.bat                         (Windows)   or   sh build.sh   (Linux / Mac)
dotnet run --project test/Prove     all tests must pass
```

`inverenza-z.sln` opens everything in Visual Studio, Rider or VS Code.

- If you touch an engine, the tests compare its logits with an independent numpy reference on tiny fake models.
  A new architecture or format needs a new fake model: see the generators in `test/genera/` (Python + numpy).
- Files in `comune/` are compiled into several programs: a change there affects all of them.
- GgufServer and `inverenza-z` talk to the engines only through `comune/contratto/IMotore.cs` (`IMotore`, `IFabbricaMotore`).
  A new engine implements them in its own `PerServer.cs` (a few lines that point to what the engine already has).
- Before and after a refactoring, run the tests with the two small real models in `modelli/` (see `test/dati/veri/`):
  on the CPU every engine must give **bit-identical** logits, so any difference means something changed.
- GPU changes: run the engine with `--provagpu` and `--controlla` on real hardware, and say in the pull request which
  GPU you used (NVIDIA model / Apple chip).

## Style

- C# with top-level `Program.cs` files, Italian names and comments, like the rest of the code.
- Keep each change focused; update `README.md`, `README.it.md`, `docs/USO.md` and `CHANGELOG.md` when you add or change an option.

## License

By contributing you agree that your contribution is released under the project's MIT license.

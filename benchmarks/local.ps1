param([int]$Iterations = 100)
$ErrorActionPreference = "Stop"
cargo build --release --workspace
if ($LASTEXITCODE -ne 0) { throw "Release build failed" }
$results = @()
foreach ($shape in @(@(32,128), @(256,1024), @(1024,4096))) {
  foreach ($backend in @("reference", "blocked", "matrix")) {
    $line = & ./target/release/mesh-cli.exe bench --experts 16 --top-k 2 --input-size $shape[0] --hidden-size $shape[1] --seed 42 --iterations $Iterations --memory-budget-mib 768 --backend $backend
    if ($LASTEXITCODE -ne 0) { throw "Benchmark failed: $backend $shape" }
    $results += ($line | ConvertFrom-Json)
  }
}
$results | ConvertTo-Json -Depth 8 | Set-Content docs/benchmarks/local-results.json

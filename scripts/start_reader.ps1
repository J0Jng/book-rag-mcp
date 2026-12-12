$projectRoot = Split-Path -Parent $PSScriptRoot
$readerHost = '127.0.0.1'
$readerPort = 8000
$readerUrl = "http://${readerHost}:${readerPort}"

$uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $uv) {
    [Console]::Error.WriteLine('uv was not found on PATH. Install uv and reopen PowerShell.')
    exit 1
}

$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $readerPort)
try {
    $listener.ExclusiveAddressUse = $true
    $listener.Start()
} catch [System.Net.Sockets.SocketException] {
    [Console]::Error.WriteLine("Cannot bind ${readerUrl}. Port $readerPort may be in use. Close the program using it or run Book-RAG on a different port with web --host --port.")
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
} finally {
    $listener.Stop()
}

Write-Host "Starting Book-RAG at $readerUrl. Open it when Uvicorn is ready. Press Ctrl+C to stop."
& $uv.Source --directory $projectRoot run book-rag-mcp web --host $readerHost --port $readerPort
exit $LASTEXITCODE

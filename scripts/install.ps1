# Setup verifies the primary signature and its own hash after this HTTPS bootstrap.
# The body runs in a child scope: `irm | iex` runs a script in the caller's scope, and the user's
# window stays open, so its preferences, variables and function must not stay set there. The
# arguments go in as one array, so none of them is read as a parameter name on the way.
& {
    param($cliArgs)
    $ErrorActionPreference = 'Stop'
    $VerbosePreference = 'SilentlyContinue'
    $DebugPreference = 'SilentlyContinue'
    # Windows PowerShell 5.1 runs on .NET Framework, which has no RuntimeInformation.OSArchitecture.
    # The machine-wide PROCESSOR_ARCHITECTURE names the OS CPU even under WOW64 or x64 emulation on
    # Arm64.
    if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT -or
        -not [Environment]::Is64BitProcess -or
        [Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITECTURE', 'Machine') -ne 'AMD64') {
        [Console]::Error.WriteLine('larch setup: unsupported OS or CPU; 64-bit x86 Windows is required')
        $global:LASTEXITCODE = 1; return
    }
    # .NET Framework can default to TLS 1.0, which GitHub refuses; SystemDefault (0) already allows
    # 1.2.
    if ($PSVersionTable.PSEdition -ne 'Core' -and [int][Net.ServicePointManager]::SecurityProtocol -ne 0) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    }
    # The one place the release repository is named here.
    $repo = 'Arkaya-Labs/Larch'
    $repoPattern = [regex]::Escape($repo)
    $target = 'x86_64-pc-windows-msvc'
    $channel = 'stable'
    $comingSoon = $false
    # With no options but --channel, setup opens its window; --terminal or any other option keeps it
    # here. --terminal is this script's own and is not passed on.
    $terminal = $false
    $pass = @()
    for ($i = 0; $i -lt $cliArgs.Count; $i++) {
        if ($cliArgs[$i] -eq '--channel') { $i++; if ($i -ge $cliArgs.Count) { throw '--channel requires a value' }; $channel = $cliArgs[$i]; $pass += '--channel', $channel }
        elseif ($cliArgs[$i] -like '--channel=*') { $channel = $cliArgs[$i].Substring(10); $pass += $cliArgs[$i] }
        elseif ($cliArgs[$i] -eq '--terminal') { $terminal = $true }
        else { $terminal = $true; $pass += $cliArgs[$i] }
    }
    if ($channel -notmatch '^[A-Za-z0-9_-]+$') { throw 'invalid channel' }
    $token = $env:LARCH_RELEASES_TOKEN
    if ($token -and $token -match '\s') { throw 'invalid release token' }
    $temp = Join-Path ([IO.Path]::GetTempPath()) ('larch-setup-' + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $temp | Out-Null
    # Redirects are followed by hand so the token never leaves the first request, every hop must be
    # HTTPS, and PowerShell 5.1 and 7 behave alike (their Invoke-WebRequest differ on a stopped
    # redirect).
    function Get-ReleaseFile([string]$Url, [string]$File, [string]$Accept) {
        $uri = [Uri]$Url
        $auth = $token
        for ($hop = 0; $hop -le 6; $hop++) {
            $request = [Net.HttpWebRequest]::Create($uri)
            $request.AllowAutoRedirect = $false
            $request.Accept = $Accept
            $request.UserAgent = 'larch-setup-bootstrap'
            if ($auth) { $request.Headers['Authorization'] = 'Bearer ' + $auth }
            # Without auto-redirect both runtimes return 2xx and 3xx and throw on any other status.
            $response = $request.GetResponse()
            try {
                if ([int]$response.StatusCode -ge 300) {
                    $uri = [Uri]::new($uri, [string]$response.Headers['Location'])
                    if ($uri.Scheme -ne 'https') { throw 'release redirect must use HTTPS' }
                    $auth = $null
                    continue
                }
                $out = [IO.File]::Create($File)
                try { $response.GetResponseStream().CopyTo($out) } finally { $out.Close() }
                return
            } finally { $response.Close() }
        }
        throw 'too many release redirects'
    }
    try {
        $api = "https://api.github.com/repos/$repo"
        $pointerFile = Join-Path $temp pointer.json
        if ($token) { Get-ReleaseFile "$api/contents/$channel.json`?ref=channels" $pointerFile 'application/vnd.github.raw+json' }
        else { Get-ReleaseFile "https://raw.githubusercontent.com/$repo/channels/$channel.json" $pointerFile 'application/json' }
        $pointer = Get-Content -Raw -LiteralPath $pointerFile | ConvertFrom-Json
        if ($pointer.schema -ne 1 -or $pointer.channel -cne $channel) { throw 'unsupported pointer or wrong channel' }
        $setup = $pointer.setup.$target
        # A release that does not build Windows has no Windows setup in its pointer.
        if ($null -ne $pointer.setup -and $null -eq $setup) { $comingSoon = $true; throw 'no Windows build' }
        if ($null -eq $setup -or $setup.sha256 -notmatch '^[0-9a-fA-F]{64}$' -or $setup.size -le 0) { throw 'channel has no valid setup for this target' }
        $url = [string]$setup.url
        if ($url -notmatch ('^https://github\.com/' + $repoPattern + '/releases/download/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$')) { throw 'setup URL is outside the release repository' }
        $tag = $Matches[1]; $name = $Matches[2]
        if ($tag -in @('.','..') -or $name -in @('.','..')) { throw 'invalid release path' }
        if ($token) {
            $assetsFile = Join-Path $temp assets.json
            Get-ReleaseFile "$api/releases/tags/$tag" $assetsFile 'application/vnd.github+json'
            $release = Get-Content -Raw -LiteralPath $assetsFile | ConvertFrom-Json
            $asset = @($release.assets | Where-Object { $_.name -ceq $name })
            if ($asset.Count -ne 1 -or $asset[0].url -notmatch ('^https://api\.github\.com/repos/' + $repoPattern + '/releases/assets/[0-9]+$')) { throw 'setup asset is missing' }
            $url = $asset[0].url
        }
        $exe = Join-Path $temp larch-setup.exe
        Get-ReleaseFile $url $exe 'application/octet-stream'
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $exe).Hash -ine $setup.sha256 -or (Get-Item -LiteralPath $exe).Length -ne $setup.size) { throw 'setup checksum or size mismatch; retry the install command' }
        if (-not $terminal) {
            & $exe window --bootstrap @pass
            if ($LASTEXITCODE -ne 0) { [Console]::Error.WriteLine('larch setup: the installer window did not open, so setup continues here'); $terminal = $true }
        }
        if ($terminal) { & $exe install --bootstrap @pass }
        $result = $LASTEXITCODE
    } catch {
        if ($comingSoon) { [Console]::Error.WriteLine("larch setup: Larch for Windows is coming soon; this release does not include it. See https://github.com/$repo") } else { [Console]::Error.WriteLine("larch setup: $($_.Exception.GetBaseException().Message); check the connection and retry") }
        $result = 1
    } finally {
        Remove-Item -LiteralPath $temp -Recurse -Force
    }
    $global:LASTEXITCODE = $result
} $args
# Run as a file, `exit` sets the process exit code. Run through `& ([scriptblock]::Create(irm ...))`
# or `irm | iex`, `exit` would close the user's PowerShell window and the error with it, so the
# script only leaves the code in $LASTEXITCODE.
if ($MyInvocation.MyCommand.Path) { exit $LASTEXITCODE }

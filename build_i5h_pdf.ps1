param(
    [string]$Distro = 'EmbodiedX-Humble',
    [string]$Browser = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
)

$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path -LiteralPath $PSScriptRoot).Path
$buildName = '.i5h-pdf-' + [guid]::NewGuid().ToString('N')
$scratch = Join-Path $workspace $buildName
if (-not (Test-Path -LiteralPath $Browser -PathType Leaf)) {
    throw 'Point -Browser to a Chromium or Microsoft Edge executable.'
}

New-Item -ItemType Directory -Path $scratch | Out-Null
Push-Location -LiteralPath $workspace
try {
    # The source retains its local evidence links; the PDF keeps only portable links.
    @'
function Para(paragraph)
    for i, element in ipairs(paragraph.content) do
        if element.t == 'Link' and not element.target:match('^https?://') then
            while #paragraph.content >= i do
                table.remove(paragraph.content)
            end
            return paragraph
        end
    end
end
'@ | Set-Content -Encoding ascii -LiteralPath (Join-Path $scratch 'print-links.lua')

    & wsl.exe -d $Distro --exec pandoc --from=markdown --to=html5 --standalone --self-contained `
        --metadata lang=en --metadata 'pagetitle=PPO Wall Avoidance on AUBO i5H' `
        --css paper-layout.css --lua-filter "$buildName/print-links.lua" `
        --output "$buildName/paper.html" i5h-paper-results-draft.md
    if ($LASTEXITCODE -ne 0) { throw 'Pandoc failed to render the paper source.' }

    $html = [uri]::new((Join-Path $scratch 'paper.html')).AbsoluteUri
    $pdf = Join-Path $scratch 'paper.pdf'
    $profile = Join-Path $scratch 'profile'
    $engineArgs = @('--headless=new', '--disable-gpu', '--no-pdf-header-footer',
                    "--user-data-dir=`"$profile`"", "--print-to-pdf=`"$pdf`"", "`"$html`"")
    $process = Start-Process -FilePath $Browser -ArgumentList $engineArgs -WindowStyle Hidden -PassThru -Wait
    if ($process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $pdf -PathType Leaf) -or
        (Get-Item -LiteralPath $pdf).Length -eq 0) {
        throw 'Chromium failed to produce the PDF.'
    }
    Copy-Item -LiteralPath $pdf -Destination (Join-Path $workspace 'i5h-ppo-avoidance.pdf') -Force
}
finally {
    Pop-Location
    if (Test-Path -LiteralPath $scratch -PathType Container) {
        $resolvedScratch = (Resolve-Path -LiteralPath $scratch).Path
        if ((Split-Path $resolvedScratch -Parent) -eq $workspace -and
            (Split-Path $resolvedScratch -Leaf) -eq $buildName) {
            Remove-Item -LiteralPath $resolvedScratch -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

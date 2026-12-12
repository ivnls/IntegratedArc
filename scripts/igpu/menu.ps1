# A console menu that changes the running game: switches groups of passes off
# (or to every 2nd / 4th frame), and the indirect-light level and largest
# texture size, by writing the file the layer re-reads twice a second
# (VICTORY_SKIP_FILE; pipeline.rs `live_read`). A stand-in for victory-rx580's
# .NET mod menu, which needs the .NET SDK to build.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\igpu\menu.ps1
#
# Works with or without the game running; run_igpu.ps1 opens it beside the game.
# Keys: up/down move, Enter or space change, + / - level, T texture size,
#       D defaults, Q quit. The state is kept for the next start.
param(
    [string]$State = (Join-Path $env:LOCALAPPDATA 'victory-igpu'),
    # Write the skip file from the saved state (or the defaults) and exit.
    [switch]$WriteOnly
)
$ErrorActionPreference = 'Stop'
$skipDir = Join-Path $PSScriptRoot 'skip'
$skipFile = Join-Path $State 'skip.txt'
$stateFile = Join-Path $State 'menu.json'
New-Item -ItemType Directory -Force $State | Out-Null

# Group name, what it is, and its default (0 off, 2/4 every Nth frame, 1 on).
# Defaults: what proved safe and cheaper in the run log (5.19); left on: the
# ambient light hangs on the screen probes, culling and the main shadows.
$groups = @(
    @('fog',        'Neblina e atmosfera',               0),
    @('fogvol',     'Neblina volumetrica',               0),
    @('dof',        'Profundidade de campo (desfoque)',  0),
    @('farshadow',  'Sombras distantes',                 0),
    @('refl',       'Reflexos nos objetos (~20 ms)',     0),
    @('waterrefl',  'Reflexos da agua (EXPERIMENTAL)',   0),
    @('waterlight', 'Luz atraves da agua (~20-60 ms)',    1),
    @('watertiles', 'Mapa da agua (sem: blocos pretos)',  1),
    @('cloudbake',  'Preparo das nuvens',                0),
    @('ao',         'Oclusao ambiente (AO)',             0),
    @('bvhskin',    'Skinning para o BVH (RT)',          0),
    @('sprays',     'Spray / pichacoes',                 0),
    @('spfilter',   'Filtro das sondas de tela',         0),
    @('spinject',   'Injecao nas sondas de tela',        0),
    @('sptrace',    'Raios das sondas de tela',          0),
    @('killfx',     'Efeito de morte (evita travamento)',0),
    @('water',      'Agua (pode deixar buracos)',        1),
    @('suncascades','Sombras do sol (cascatas)',          1),
    @('hairshadow', 'Sombra do cabelo (~28 ms)',         0),
    @('pair77',     'Duas passadas sem nome (~22 ms)',   2),
    @('shadow',     'Sombras principais',                1),
    @('probes',     'Sondas de luz (escurece!)',         1),
    @('probegather','Coleta das sondas (escurece!)',     1),
    @('hzb',        'Oclusao por HZB (culling)',         1),
    @('octa',       'Arvores a media distancia (octa)',  1),
    @('treecull',   'Culling das arvores (com malha)',   1),
    @('treeimp',    'Culling das arvores (so impostor)', 1),
    @('octaslod',   'Arvores de longe (impostores octa)', 1),
    @('hzbcpu',     'HZB na CPU',                        1),
    @('cullprev',   'Culling do frame anterior',         1),
    @('ptfxhit',    'Particulas de impacto',             1),
    @('blooddecal', 'Decalques de sangue',               1),
    @('bloodcut',   'Cortes de sangue',                  1)
)
$levels = @(0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
# The least light in the shadows (layer: @floor=, ambient.rs `least`).
$floors = @(0.0, 0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.75, 1.0)
$texSizes = @(128, 256, 512, 1024)
# Pedestrians and vehicles (population.rs): P and V step through these.
$popLevels = @(1.0, 0.6, 0.3, 0.0)

function Default-State {
    $s = [ordered]@{ groups = [ordered]@{}; ambient = 1.5; floor = 0.15; texmax = 128; xess = '1,1,1,1'; crowd = 1.0; traffic = 1.0 }
    foreach ($g in $groups) { $s.groups[$g[0]] = $g[2] }
    $s
}
function Load-State {
    $s = Default-State
    if (Test-Path $stateFile) {
        try {
            $j = Get-Content $stateFile -Raw | ConvertFrom-Json
            foreach ($g in $groups) { if ($null -ne $j.groups.($g[0])) { $s.groups[$g[0]] = [int]$j.groups.($g[0]) } }
            if ($j.ambient) { $s.ambient = [double]$j.ambient }
            if ($j.texmax) { $s.texmax = [int]$j.texmax }
            if ($j.xess) { $s.xess = [string]$j.xess }
            if ($null -ne $j.crowd) { $s.crowd = [double]$j.crowd }
            if ($null -ne $j.traffic) { $s.traffic = [double]$j.traffic }
            if ($null -ne $j.floor) { $s.floor = [double]$j.floor }
        } catch { }
    }
    $s
}
function Save-State($s) {
    $s | ConvertTo-Json -Depth 4 | Set-Content $stateFile -Encoding UTF8
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.AppendLine('# written by scripts\igpu\menu.ps1; the layer re-reads it twice a second')
    [void]$sb.AppendLine(('@ambient={0}' -f ([string]$s.ambient).Replace(',', '.')))
    [void]$sb.AppendLine("@texmax=$($s.texmax)")
    # XeSS signs: jitter x, y and motion vectors x, y (sr.rs `read_live`)
    [void]$sb.AppendLine("@xess=$($s.xess)")
    # pedestrians and traffic, 0 to 1.5 (apps/victory population.rs)
    [void]$sb.AppendLine(('@crowd={0}' -f ([string]$s.crowd).Replace(',', '.')))
    [void]$sb.AppendLine(('@traffic={0}' -f ([string]$s.traffic).Replace(',', '.')))
    [void]$sb.AppendLine(('@floor={0}' -f ([string]$s.floor).Replace(',', '.')))
    foreach ($g in $groups) {
        $rate = $s.groups[$g[0]]
        if ($rate -eq 1) { continue }
        $f = Join-Path $skipDir "skip_$($g[0]).txt"
        if (-not (Test-Path $f)) { continue }
        [void]$sb.AppendLine("# $($g[0])")
        [void]$sb.AppendLine("%$rate")
        foreach ($l in Get-Content $f) { if ($l -match '^([0-9a-f]{16})') { [void]$sb.AppendLine($Matches[1]) } }
    }
    # Written whole and renamed, so the layer never reads half a file.
    $tmp = "$skipFile.tmp"
    [IO.File]::WriteAllText($tmp, $sb.ToString())
    Move-Item $tmp $skipFile -Force
}
function Rate-Text([int]$r) {
    switch ($r) { 0 { 'DESLIGADO   ' } 2 { 'a cada 2 fr.' } 4 { 'a cada 4 fr.' } default { 'ligado      ' } }
}
function Next-Rate([int]$r) {
    switch ($r) { 1 { 0 } 0 { 2 } 2 { 4 } default { 1 } }
}

$s = Load-State
Save-State $s
if ($WriteOnly) { return }
$sel = 0
$rows = $groups.Count + 3
while ($true) {
    Clear-Host
    $running = [bool](Get-Process integratedarc, victory -ErrorAction SilentlyContinue)
    Write-Host ("  Menu iGPU  -  jogo {0}  -  arquivo: {1}" -f $(if ($running) { 'RODANDO' } else { 'fechado' }), $skipFile)
    Write-Host '  setas: mover   Enter/espaco ou +/-: mudar   T: texturas   P: pedestres   V: veiculos   D: padrao   Q: sair'
    Write-Host ''
    for ($i = 0; $i -lt $rows; $i++) {
        $mark = if ($i -eq $sel) { '>' } else { ' ' }
        if ($i -lt $groups.Count) {
            $g = $groups[$i]; $r = $s.groups[$g[0]]
            $color = if ($r -eq 1) { 'Gray' } elseif ($r -eq 0) { 'Yellow' } else { 'Cyan' }
            Write-Host (" {0} {1}  {2,-12} {3}" -f $mark, (Rate-Text $r), $g[0], $g[1]) -ForegroundColor $color
        } elseif ($i -eq $groups.Count) {
            Write-Host (" {0} Luz ambiente (substituto do RT): {1}" -f $mark, $s.ambient) -ForegroundColor Green
        } elseif ($i -eq $groups.Count + 1) {
            Write-Host (" {0} Piso de luz (clareia as sombras): {1}" -f $mark, $s.floor) -ForegroundColor Green
        } else {
            Write-Host (" {0} Textura maxima (novas texturas): {1} px" -f $mark, $s.texmax) -ForegroundColor Green
        }
    }
    Write-Host ("   Pedestres: {0:P0}   Veiculos: {1:P0}  (P e V; menos = menos CPU na cidade, aos poucos)" -f [double]$s.crowd, [double]$s.traffic) -ForegroundColor Green
    Write-Host ''
    Write-Host '  Mudancas valem em ~0,5 s. Textura maxima vale para texturas carregadas depois.'
    Write-Host '  Grupos marcados "escurece!" apagam a luz ambiente. Enter/+ sobe, - desce (luz e piso).'
    $k = [Console]::ReadKey($true)
    $changed = $true
    switch ($k.Key) {
        'UpArrow'   { $sel = ($sel - 1 + $rows) % $rows; $changed = $false }
        'DownArrow' { $sel = ($sel + 1) % $rows; $changed = $false }
        'Q'         { return }
        'D'         { $s = Default-State }
        'T'         { $s.texmax = $texSizes[([array]::IndexOf($texSizes, [int]$s.texmax) + 1) % $texSizes.Count] }
        'P'         { $s.crowd = $popLevels[([array]::IndexOf($popLevels, [double]$s.crowd) + 1) % $popLevels.Count] }
        'V'         { $s.traffic = $popLevels[([array]::IndexOf($popLevels, [double]$s.traffic) + 1) % $popLevels.Count] }
        { $_ -in 'OemPlus', 'Add', 'OemMinus', 'Subtract', 'Enter', 'Spacebar' } {
            $up = $_ -notin 'OemMinus', 'Subtract'
            if ($sel -lt $groups.Count) {
                if ($_ -in 'Enter', 'Spacebar') { $n = $groups[$sel][0]; $s.groups[$n] = Next-Rate $s.groups[$n] } else { $changed = $false }
            } elseif ($sel -eq $groups.Count + 2) {
                $s.texmax = $texSizes[([array]::IndexOf($texSizes, [int]$s.texmax) + 1) % $texSizes.Count]
            } else {
                $list = if ($sel -eq $groups.Count) { $levels } else { $floors }
                $key = if ($sel -eq $groups.Count) { 'ambient' } else { 'floor' }
                $i = [array]::IndexOf($list, [double]$s[$key])
                if ($i -lt 0) { $i = 0 }
                $s[$key] = $list[$(if ($up) { [Math]::Min($i + 1, $list.Count - 1) } else { [Math]::Max($i - 1, 0) })]
            }
        }
        default { $changed = $false }
    }
    if ($changed) { Save-State $s }
}

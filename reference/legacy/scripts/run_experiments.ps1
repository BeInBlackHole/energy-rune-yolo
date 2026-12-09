# Batch comparison: different architecture / different label alignment
$ErrorActionPreference = 'Stop'
$PY  = 'D:\envs\yolo\Scripts\python.exe'
$DIR = 'D:\yolo'
$DS  = 'D:\datasets\energy_rune'
$LOG = 'D:\yolo-runs\experiment_log.txt'

Set-Location $DIR
function Log($m) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'HH:mm:ss'), $m
    Write-Host $line
    Add-Content -Path $LOG -Value $line
}

New-Item -ItemType Directory -Force -Path 'D:\yolo-runs' | Out-Null
Set-Content -Path $LOG -Value ("batch experiments " + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))

Move-Item 'D:\yolo\yolo11n.pt' 'D:\yolo-weights\yolo11n.pt' -Force -ErrorAction SilentlyContinue

# ---- A: yolo11n on original labels ----
Log 'A start: yolo11n'
& $PY "$DIR\scripts\prepare_dataset.py" --classes "blue,red" --frames "$DS\frames2" --labels "$DS\labels2" --out "$DS\yolo2" --val-clips "04,12,16" | Out-Null
& $PY "$DIR\scripts\train.py" --data "$DS\yolo2\data.yaml" --model 'D:\yolo-weights\yolo11n.pt' --name energy_v14_yolo11n --epochs 180 --batch 16 --workers 2 | Out-Null
Log 'A done'

# ---- B: full label alignment + yolo26n ----
Log 'B start: aligned labels + yolo26n'
& $PY "$DIR\scripts\fix_all_labels.py" | Out-Null
& $PY "$DIR\scripts\prepare_dataset.py" --classes "blue,red" --frames "$DS\frames2" --labels "$DS\labels2" --out "$DS\yolo2" --val-clips "04,12,16" | Out-Null
& $PY "$DIR\scripts\train.py" --data "$DS\yolo2\data.yaml" --name energy_v15_aligned --epochs 180 --batch 16 --workers 2 | Out-Null
Log 'B done'

# ---- summary ----
Log 'summary'
foreach ($m in @('energy_blade_v11','energy_v14_yolo11n','energy_v15_aligned')) {
    $p = Join-Path 'D:\yolo-runs' (Join-Path $m 'results.csv')
    if (Test-Path $p) {
        $rows = Import-Csv $p
        $b = $rows | Sort-Object { [double]$_.'metrics/mAP50-95(B)' } -Descending | Select-Object -First 1
        Log ("{0}  mAP50={1}  mAP50-95={2}  epoch={3}" -f $m, [math]::Round([double]$b.'metrics/mAP50(B)',4), [math]::Round([double]$b.'metrics/mAP50-95(B)',4), $b.epoch)
    }
}
Log 'ALL DONE'

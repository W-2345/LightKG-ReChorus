$ErrorActionPreference = 'Stop'

$python = 'E:\Anaconda\anaconda3\envs\pytorch_gpu\python.exe'
$workspace = Split-Path -Parent $PSScriptRoot
$workspaceSrc = Join-Path $workspace 'work\ReChorus1.0\src'
$src = if (Test-Path -LiteralPath $workspaceSrc) {
    $workspaceSrc
}
else {
    Join-Path $workspace 'src'
}
$runRoot = Split-Path -Parent $src
foreach ($modelDir in @('LightKG', 'KDA', 'SLRCPlus', 'CFKG', 'LightKG_no_cos')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $runRoot "log\$modelDir"), (Join-Path $runRoot "model\$modelDir") | Out-Null
}
$output = Join-Path $PSScriptRoot 'stdout'
New-Item -ItemType Directory -Force -Path $output | Out-Null

$common = @(
    '--gpu', '0',
    '--random_seed', '2020',
    '--num_workers', '0',
    '--topk', '5,10,20',
    '--metric', 'NDCG,HR',
    '--early_stop', '0'
)

$runs = @(
    @{
        Name = 'LightKG_Grocery_seed2020'
        Args = @(
            '--model_name', 'LightKG',
            '--emb_size', '64', '--n_layers', '2',
            '--cos_loss', '1', '--beta_u', '1e-6', '--beta_i', '1e-7',
            '--contrastive_batch', '64', '--include_attr', '0',
            '--lr', '1e-3', '--l2', '1e-5',
            '--batch_size', '2048', '--eval_batch_size', '2048',
            '--dataset', 'Grocery_and_Gourmet_Food', '--epoch', '20'
        )
    },
    @{
        Name = 'KDA_Grocery_seed2020'
        Args = @(
            '--model_name', 'KDA',
            '--emb_size', '64', '--include_attr', '1', '--freq_rand', '0',
            '--lr', '1e-3', '--l2', '1e-6',
            '--num_heads', '4', '--history_max', '20',
            '--batch_size', '1024', '--eval_batch_size', '64',
            '--dataset', 'Grocery_and_Gourmet_Food', '--epoch', '20'
        )
    },
    @{
        Name = 'SLRCPlus_Grocery_seed2020'
        Args = @(
            '--model_name', 'SLRCPlus',
            '--emb_size', '64', '--include_attr', '0',
            '--lr', '5e-4', '--l2', '1e-5',
            '--batch_size', '2048', '--eval_batch_size', '64',
            '--dataset', 'Grocery_and_Gourmet_Food', '--epoch', '20'
        )
    },
    @{
        Name = 'CFKG_Grocery_seed2020'
        Args = @(
            '--model_name', 'CFKG',
            '--emb_size', '64', '--margin', '1',
            '--include_attr', '1', '--lr', '1e-4', '--l2', '1e-8',
            '--batch_size', '2048', '--eval_batch_size', '64',
            '--dataset', 'Grocery_and_Gourmet_Food', '--epoch', '20'
        )
    },
    @{
        Name = 'LightKG_ml1m_seed2020'
        Args = @(
            '--model_name', 'LightKG',
            '--emb_size', '64', '--n_layers', '2',
            '--cos_loss', '1', '--beta_u', '1e-5', '--beta_i', '1e-7',
            '--contrastive_batch', '64', '--include_attr', '1',
            '--lr', '1e-3', '--l2', '1e-5',
            '--batch_size', '2048', '--eval_batch_size', '2048',
            '--dataset', 'ml-1m', '--epoch', '8'
        )
    },
    @{
        Name = 'KDA_ml1m_seed2020'
        Args = @(
            '--model_name', 'KDA',
            '--emb_size', '64', '--include_attr', '1', '--freq_rand', '0',
            '--lr', '1e-3', '--l2', '1e-6',
            '--num_heads', '4', '--history_max', '20',
            '--batch_size', '1024', '--eval_batch_size', '64',
            '--dataset', 'ml-1m', '--epoch', '8'
        )
    },
    @{
        Name = 'SLRCPlus_ml1m_seed2020'
        Args = @(
            '--model_name', 'SLRCPlus',
            '--emb_size', '64', '--include_attr', '1',
            '--lr', '5e-4', '--l2', '1e-5',
            '--batch_size', '2048', '--eval_batch_size', '64',
            '--dataset', 'ml-1m', '--epoch', '8'
        )
    },
    @{
        Name = 'CFKG_ml1m_seed2020'
        Args = @(
            '--model_name', 'CFKG',
            '--emb_size', '64', '--margin', '1',
            '--include_attr', '1', '--lr', '1e-4', '--l2', '1e-8',
            '--batch_size', '2048', '--eval_batch_size', '64',
            '--dataset', 'ml-1m', '--epoch', '8'
        )
    },
    @{
        Name = 'LightKG_no_cos_Grocery_seed2020'
        Args = @(
            '--model_name', 'LightKG',
            '--emb_size', '64', '--n_layers', '2',
            '--cos_loss', '0', '--beta_u', '1e-6', '--beta_i', '1e-7',
            '--contrastive_batch', '64', '--include_attr', '0',
            '--lr', '1e-3', '--l2', '1e-5',
            '--batch_size', '2048', '--eval_batch_size', '2048',
            '--dataset', 'Grocery_and_Gourmet_Food', '--epoch', '20',
            '--log_file', '../log/LightKG_no_cos/LightKG_no_cos__Grocery_and_Gourmet_Food__2020__.txt',
            '--model_path', '../model/LightKG_no_cos/LightKG_no_cos__Grocery_and_Gourmet_Food__2020__.pt'
        )
    }
)

$statusFile = Join-Path $PSScriptRoot 'run_status.csv'
'Run,ExitCode,Started,Finished' | Set-Content -Encoding UTF8 $statusFile

Push-Location $src
try {
    foreach ($run in $runs) {
        $started = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        $outFile = Join-Path $output ($run.Name + '.log')
        Write-Host "START $($run.Name) $started"
        & $python -u main.py @($run.Args + $common) *> $outFile
        $exitCode = $LASTEXITCODE
        $finished = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
        Add-Content -Encoding UTF8 $statusFile "$($run.Name),$exitCode,$started,$finished"
        Write-Host "END   $($run.Name) exit=$exitCode $finished"
    }
}
finally {
    Pop-Location
}

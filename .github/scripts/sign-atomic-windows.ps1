param([Parameter(Mandatory)][string]$Folder, [switch]$VerifyOnly)
$ErrorActionPreference = 'Stop'
$files = @(Get-ChildItem -LiteralPath $Folder -File | Where-Object {
    $_.Name -in @('strata-poly.exe', 'maya-ds4.exe')
})
if ($files.Count -ne 2) { throw 'Missing project executable' }
$expected = az keyvault certificate show --vault-name $env:AZURE_KEY_VAULT --name $env:AZURE_CODESIGN_CERT --query x509ThumbprintHex -o tsv
if ($LASTEXITCODE -ne 0 -or !$expected) { throw 'Cannot identify the Atomic certificate' }
if (!$VerifyOnly) {
    dotnet tool install --tool-path "$env:RUNNER_TEMP/sign-tool" AzureSignTool --version 7.0.1
    if ($LASTEXITCODE) { throw 'Could not install AzureSignTool' }
    $token = az account get-access-token --resource https://vault.azure.net --query accessToken -o tsv
    if ($LASTEXITCODE -ne 0 -or !$token) { throw 'Cannot obtain Key Vault token' }
    Write-Output "::add-mask::$token"
    & "$env:RUNNER_TEMP/sign-tool/AzureSignTool.exe" sign --azure-key-vault-url "https://$env:AZURE_KEY_VAULT.vault.azure.net" --azure-key-vault-certificate $env:AZURE_CODESIGN_CERT --azure-key-vault-accesstoken $token --file-digest sha256 --timestamp-rfc3161 http://timestamp.digicert.com --timestamp-digest sha256 $files.FullName
    if ($LASTEXITCODE) { throw 'Authenticode signing failed' }
}
$signtool = Get-ChildItem "${env:ProgramFiles(x86)}/Windows Kits/10/bin/*/x64/signtool.exe" | Sort-Object FullName -Descending | Select-Object -First 1
foreach ($file in $files) {
    & $signtool.FullName verify /pa $file.FullName
    if ($LASTEXITCODE) { throw "Invalid signature on $($file.Name)" }
    $signature = Get-AuthenticodeSignature -LiteralPath $file.FullName
    if ($signature.SignerCertificate.Thumbprint -ne $expected -or !$signature.TimeStamperCertificate) {
        throw "Unexpected signer or missing timestamp on $($file.Name)"
    }
}

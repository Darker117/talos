; Talos - Windows installer wizard (Inno Setup 6.7+)
;   build.ps1 builds everything, or:  ISCC /DAppVersion=0.1.0 installer\talos.iss
; Installs per-user by default (no admin prompt); the wizard offers "install for all users" too.

#ifndef AppVersion
  #define AppVersion "0.2.0"
#endif
#ifndef FileVersion
  #define FileVersion AppVersion
#endif
#define AppName "Talos"
#define AppExe "Talos.exe"
#define CliExe "talos-cli.exe"

[Setup]
AppId={{5B7E3C1A-9D2F-4E8B-A1C6-7F3D2E9B4A10}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Talos
AppComments=Run giant mixture-of-experts language models on the hardware you have
VersionInfoVersion={#FileVersion}
VersionInfoDescription={#AppName} Setup
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
DisableReadyPage=no
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir=..\dist
OutputBaseFilename=TalosSetup-{#AppVersion}
SetupIconFile=..\assets\talos.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
WizardSizePercent=110
WizardImageFile=..\assets\wizard-side.bmp,..\assets\wizard-side@2x.bmp
WizardSmallImageFile=..\assets\wizard-small.bmp,..\assets\wizard-small@2x.bmp
ChangesAssociations=yes
Compression=lzma2/ultra64
SolidCompression=yes
ChangesEnvironment=yes
CloseApplications=yes
RestartApplications=no
SetupMutex=TalosSetupMutex

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
WelcomeLabel2=This will install [name/ver] on your computer.%n%nTalos runs huge mixture-of-experts language models, like DeepSeek-V4.1-Flash, on everyday PCs by spreading the weights across your GPU memory, RAM and SSD.%n%nNo Python, drivers or command line needed: pick a model in the app and it downloads and runs.
FinishedLabel=Talos is installed.%n%nTo get a model, paste a Hugging Face link (or a model name) into the message box and press Enter. Talos checks your GPU (NVIDIA, AMD or Intel), picks the right engine and model size, and fixes most problems by itself.%n%nAlready have .gguf files? Talos lists the ones in LM Studio, Ollama and Downloads by itself; double-click any other .gguf to run it.%n%nThe setup guide is in the Start menu if you want to follow along.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "addtopath"; Description: "Add talos-cli to PATH (use Talos from any terminal)"; GroupDescription: "Command line:"
Name: "ggufopen"; Description: "Double-click a .gguf model file to run it in Talos"; GroupDescription: "GGUF model files:"

[InstallDelete]
; clear the previous runtime on upgrade so no stale modules linger
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Talos\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
; llama.cpp engine (Vulkan build: runs on NVIDIA, AMD and Intel GPUs). build.ps1 fetches it into vendor\.
Source: "..\vendor\llama-vulkan\*"; DestDir: "{app}\backend\llama-vulkan"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "..\THIRD-PARTY-NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\talos\web\guide.html"; DestDir: "{app}"; DestName: "Setup Guide.html"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; Comment: "Run giant MoE models on your hardware"
Name: "{autoprograms}\{#AppName} Terminal"; Filename: "{app}\{#CliExe}"; Comment: "Talos terminal chat"
Name: "{autoprograms}\{#AppName} Setup Guide"; Filename: "{app}\Setup Guide.html"; Comment: "How to get a model, chat, and fix problems"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Registry]
; .gguf files: "Run in Talos" in File Explorer's right-click menu and Open with list (always). Talos becomes the
; double-click app only when the ggufopen task is ticked AND no other app owns .gguf (see [Code]); uninstall
; gives the extension back only if it still points to Talos.
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.gguf"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.gguf\shell"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\Applications\{#AppExe}"; Flags: uninsdeletekeyifempty
Root: HKA; Subkey: "Software\Classes\Talos.gguf"; ValueType: string; ValueName: ""; ValueData: "GGUF model"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Talos.gguf\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExe},0"
Root: HKA; Subkey: "Software\Classes\Talos.gguf\shell\open"; ValueType: string; ValueName: ""; ValueData: "Run in Talos"
Root: HKA; Subkey: "Software\Classes\Talos.gguf\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""
Root: HKA; Subkey: "Software\Classes\.gguf\OpenWithProgids"; ValueType: string; ValueName: "Talos.gguf"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.gguf\shell\Talos"; ValueType: string; ValueName: ""; ValueData: "Run in Talos"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.gguf\shell\Talos"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\{#AppExe},0"
Root: HKA; Subkey: "Software\Classes\SystemFileAssociations\.gguf\shell\Talos\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""
Root: HKA; Subkey: "Software\Classes\Applications\{#AppExe}\SupportedTypes"; ValueType: string; ValueName: ".gguf"; ValueData: ""; Flags: uninsdeletekey

[Run]
; Windows keeps old icons in a cache: ask it to redraw shortcuts with the new one (also after an update)
Filename: "{sys}\ie4uinit.exe"; Parameters: "-show"; Flags: runhidden nowait skipifdoesntexist
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
Filename: "{app}\Setup Guide.html"; Description: "Open the setup guide (5 easy steps)"; Flags: shellexec nowait postinstall skipifsilent unchecked

[UninstallRun]
; stop Talos (and the model server it started) before files are removed
Filename: "{sys}\taskkill.exe"; Parameters: "/F /T /IM {#AppExe}"; Flags: runhidden; RunOnceId: "StopTalos"
Filename: "{sys}\taskkill.exe"; Parameters: "/F /T /IM {#CliExe}"; Flags: runhidden; RunOnceId: "StopTalosCli"

[Code]
const
  UserEnvKey = 'Environment';
  SystemEnvKey = 'SYSTEM\CurrentControlSet\Control\Session Manager\Environment';

function ClassesRoot: Integer;
begin
  if IsAdminInstallMode then Result := HKEY_LOCAL_MACHINE else Result := HKEY_CURRENT_USER;
end;

procedure ClaimGguf;
var
  Cur: String;
begin
  { never take .gguf away from an app the user already uses for it }
  if RegQueryStringValue(ClassesRoot, 'Software\Classes\.gguf', '', Cur) and (Cur <> '') and (Cur <> 'Talos.gguf') then exit;
  RegWriteStringValue(ClassesRoot, 'Software\Classes\.gguf', '', 'Talos.gguf');
end;

procedure ReleaseGguf;
var
  Cur: String;
begin
  if RegQueryStringValue(ClassesRoot, 'Software\Classes\.gguf', '', Cur) and (Cur = 'Talos.gguf') then
    RegDeleteValue(ClassesRoot, 'Software\Classes\.gguf', '');
  RegDeleteKeyIfEmpty(ClassesRoot, 'Software\Classes\.gguf\OpenWithProgids');
  RegDeleteKeyIfEmpty(ClassesRoot, 'Software\Classes\.gguf');
end;

function EnvRoot: Integer;
begin
  if IsAdminInstallMode then Result := HKEY_LOCAL_MACHINE else Result := HKEY_CURRENT_USER;
end;

function EnvKey: String;
begin
  if IsAdminInstallMode then Result := SystemEnvKey else Result := UserEnvKey;
end;

function PathHas(const Paths, Dir: String): Boolean;
begin
  Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Paths) + ';') > 0;
end;

procedure AddToPath(const Dir: String);
var
  Paths: String;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then Paths := '';
  if PathHas(Paths, Dir) then exit;
  if (Paths <> '') and (Copy(Paths, Length(Paths), 1) <> ';') then Paths := Paths + ';';
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Paths + Dir);
end;

procedure RemoveFromPath(const Dir: String);
var
  Paths: String;
  P: Integer;
begin
  if not RegQueryStringValue(EnvRoot, EnvKey, 'Path', Paths) then exit;
  Paths := ';' + Paths + ';';
  P := Pos(';' + Uppercase(Dir) + ';', Uppercase(Paths));
  if P = 0 then exit;
  Delete(Paths, P, Length(Dir) + 1);
  Paths := Copy(Paths, 2, Length(Paths) - 2);
  RegWriteExpandStringValue(EnvRoot, EnvKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    AddToPath(ExpandConstant('{app}'));
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('ggufopen') then
    ClaimGguf;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  DataDir: String;
begin
  if CurUninstallStep = usUninstall then
    RemoveFromPath(ExpandConstant('{app}'));
  if CurUninstallStep = usPostUninstall then
    ReleaseGguf;
  if CurUninstallStep = usPostUninstall then
  begin
    DataDir := ExpandConstant('{localappdata}\Talos');
    if DirExists(DataDir) and not UninstallSilent then
      if MsgBox('Also delete your Talos settings, chats and downloaded models?' + #13#10#13#10 + DataDir + #13#10#13#10 +
                'Models can be hundreds of GB. Choose No to keep them for a later reinstall.' + #13#10 +
                'Models you saved to another folder are never touched.',
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(DataDir, True, True, True);
  end;
end;

; StockAI Windows 설치 프로그램 (Inno Setup 6). release.yml이 dist\StockAI.exe를 만든 뒤 이 파일로
; dist\StockAI-Setup.exe를 만듭니다:  ISCC.exe /DMyAppVersion=1.0.0 installer\StockAI.iss
; - 관리자 권한 없이 현재 사용자에게 설치 (%LOCALAPPDATA%\Programs\StockAI)
; - 시작 메뉴·바탕화면 바로가기, 제거 프로그램 등록
; - 시세·설정·기록은 설치 폴더가 아니라 %USERPROFILE%\StockAI 에 저장되며, 제거해도 남습니다 (재설치 때 그대로 사용)

#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif
#define MyAppName "StockAI"
#define MyAppExe "StockAI.exe"

[Setup]
AppId={{8C2F6B1E-5A4D-4E7B-9C61-3F1A2B7D9E40}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher=StockAI
AppComments=미국 주식 흐름 뷰어 · 신호 · 모의매매 (수익을 보장하지 않습니다)
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=StockAI-Setup
SetupIconFile=..\assets\stockai.ico
UninstallDisplayIcon={app}\{#MyAppExe}
UninstallDisplayName={#MyAppName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
ShowLanguageDialog=auto
CloseApplications=yes

[Languages]
#if FileExists(AddBackslash(CompilerPath) + "Languages\Korean.isl")
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
#endif
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\{#MyAppExe}"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExe}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

; DraftSage Windows Setup Installer (Inno Setup 6)
; Per-user install (PrivilegesRequired=lowest -> ZERO Windows Admin UAC prompt!)
; Installs to %LOCALAPPDATA%\Programs\DraftSage with Start Menu, optional Desktop shortcut,
; optional Launch at Windows startup, and clean Apps & Features uninstaller.

#ifndef MyAppVersion
  #define MyAppVersion "0.5.10"
#endif

#define MyAppName "DraftSage"
#define MyAppPublisher "DraftSage"
#define MyAppURL "https://github.com/XYM-2001/draftsage"
#define MyAppExeName "DraftSage.exe"

[Setup]
AppId={{8E74A2B1-7C39-4E5B-9A40-D1F4B8A30912}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\..\release_assets
OutputBaseFilename=DraftSage-Setup-windows-x64
SetupIconFile=..\assets\draftsage.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "autostart"; Description: "Start DraftSage automatically when Windows starts"; GroupDescription: "Startup:"; Flags: unchecked

[Files]
Source: "..\..\dist\DraftSage\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Comment: "Riot-Compliant LoL Draft, ARAM & Mayhem Tactical Assistant"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; Comment: "Launch DraftSage Desktop App"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "DraftSage"; ValueData: """{app}\{#MyAppExeName}"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

; Inno Setup script — user installer (no Python needed on the target PC).
; STATUS: untested in the development environment (Linux).
#define AppName "Naqsh Khwan OCR"
#define AppId "naqsh-khwan-ocr"
#define AppVersion "0.1.0"
[Setup]
AppId={{7E1B7B0C-4C5D-4D3A-9A51-6A1D1F0C2B11}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
OutputDir=..\dist
OutputBaseFilename=NaqshKhwanOCR-Setup-{#AppVersion}
SetupIconFile=..\assets\icon.ico
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog
[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
[Files]
Source: "..\dist\naqsh-khwan-ocr\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\naqsh-gui.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\naqsh-gui.exe"; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Desktop shortcut"; Flags: unchecked
[Run]
Filename: "{app}\naqsh-gui.exe"; Description: "Launch"; Flags: nowait postinstall skipifsilent

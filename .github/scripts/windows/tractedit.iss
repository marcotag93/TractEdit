; TractEdit Windows Per-User Installer (Inno Setup 6.3+)
; Built via .github\scripts\windows\build-installer.ps1

#ifndef AppVersion
  #define AppVersion "0.0.0-dev"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\..\dist\TractEdit"
#endif
#ifndef InstallManifest
  #define InstallManifest "..\..\..\build\inno\.tractedit-install.json"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\.."
#endif
#ifndef OutputBaseFilename
  #define OutputBaseFilename "TractEdit-" + AppVersion + "-windows-x64-setup"
#endif

[Setup]
; Immutable AppId GUID — never change across releases so upgrades replace in place.
AppId={{C7C6BD8E-6F52-430E-B8BB-CB82DA0F1AA9}
AppName=TractEdit
AppVersion={#AppVersion}
AppVerName=TractEdit {#AppVersion}
AppPublisher=Marco Tagliaferri
AppPublisherURL=https://github.com/marcotag93/TractEdit
AppSupportURL=https://github.com/marcotag93/TractEdit/issues
AppUpdatesURL=https://github.com/marcotag93/TractEdit/releases
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DefaultDirName={autopf}\TractEdit
DefaultGroupName=TractEdit
DisableProgramGroupPage=yes
UsePreviousAppDir=yes
DirExistsWarning=no
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll
RestartApplications=no
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
SetupIconFile=..\..\..\tractedit_pkg\assets\logo.ico
UninstallDisplayIcon={app}\TractEdit.exe
UninstallDisplayName=TractEdit
ChangesAssociations=yes
OutputDir={#OutputDir}
OutputBaseFilename={#OutputBaseFilename}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Remove orphan PyInstaller internal files on in-place upgrades without touching user data.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#InstallManifest}"; DestDir: "{app}"; DestName: ".tractedit-install.json"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\TractEdit"; Filename: "{app}\TractEdit.exe"; AppUserModelID: "tractedit.app.gui"
Name: "{autodesktop}\TractEdit"; Filename: "{app}\TractEdit.exe"; Tasks: desktopicon; AppUserModelID: "tractedit.app.gui"

[Registry]
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe"; ValueType: string; ValueName: "FriendlyAppName"; ValueData: "TractEdit"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\TractEdit.exe,0"
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\TractEdit.exe"" ""%1"""
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".trk"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".trx"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".tck"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".vtk"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".vtp"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".nii"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".obj"; ValueData: ""; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Software\Classes\Applications\TractEdit.exe\SupportedTypes"; ValueType: string; ValueName: ".tractedit-session"; ValueData: ""; Flags: uninsdeletevalue

Root: HKCU; Subkey: "Software\Classes\TractEdit.Document"; ValueType: string; ValueName: ""; ValueData: "TractEdit Document"; Flags: uninsdeletekey
Root: HKCU; Subkey: "Software\Classes\TractEdit.Document\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\TractEdit.exe,0"
Root: HKCU; Subkey: "Software\Classes\TractEdit.Document\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\TractEdit.exe"" ""%1"""

; Register OpenWithProgids only: never overwrite (Default) handlers and never touch .gz.
Root: HKCU; Subkey: "Software\Classes\.trk"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.trk\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.trx"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.trx\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.tck"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.tck\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.vtk"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.vtk\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.vtp"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.vtp\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.nii"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.nii\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.obj"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.obj\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.tractedit-session"; ValueType: none; Flags: uninsdeletekeyifempty
Root: HKCU; Subkey: "Software\Classes\.tractedit-session\OpenWithProgids"; ValueType: string; ValueName: "TractEdit.Document"; ValueData: ""; Flags: uninsdeletevalue uninsdeletekeyifempty

[Run]
Filename: "{app}\TractEdit.exe"; Description: "{cm:LaunchProgram,TractEdit}"; Flags: nowait postinstall skipifsilent

[Code]
const
  FirstLaunchGuideUrl = 'https://github.com/marcotag93/TractEdit#getting-started';

var
  FirstLaunchNoteLabel: TNewStaticText;
  FirstLaunchGuideLink: TNewStaticText;

procedure FirstLaunchGuideLinkClick(Sender: TObject);
var
  ErrorCode: Integer;
begin
  ShellExec('open', FirstLaunchGuideUrl, '', '', SW_SHOWNORMAL, ewNoWait, ErrorCode);
end;

procedure InitializeWizard;
begin
  FirstLaunchNoteLabel := TNewStaticText.Create(WizardForm);
  FirstLaunchNoteLabel.Parent := WizardForm.FinishedPage;
  FirstLaunchNoteLabel.Left := WizardForm.FinishedLabel.Left;
  FirstLaunchNoteLabel.Width := WizardForm.FinishedLabel.Width;
  FirstLaunchNoteLabel.Anchors := [akLeft, akTop, akRight];
  FirstLaunchNoteLabel.AutoSize := False;
  FirstLaunchNoteLabel.WordWrap := True;
  FirstLaunchNoteLabel.ShowAccelChar := False;
  FirstLaunchNoteLabel.Caption :=
    'Optional: Windows Defender may slow down the first launch ' +
    'while scanning bundled libraries.';

  FirstLaunchGuideLink := TNewStaticText.Create(WizardForm);
  FirstLaunchGuideLink.Parent := WizardForm.FinishedPage;
  FirstLaunchGuideLink.Left := WizardForm.FinishedLabel.Left;
  FirstLaunchGuideLink.Anchors := [akLeft, akTop];
  FirstLaunchGuideLink.ShowAccelChar := False;
  FirstLaunchGuideLink.Font.Color := clHotLight;
  FirstLaunchGuideLink.Font.Style := FirstLaunchGuideLink.Font.Style + [fsUnderline];
  FirstLaunchGuideLink.Cursor := crHand;
  FirstLaunchGuideLink.Caption := 'View optional Windows first-launch guide (GitHub)';
  FirstLaunchGuideLink.OnClick := @FirstLaunchGuideLinkClick;
end;

procedure CurPageChanged(CurPageID: Integer);
var
  ShowGuide: Boolean;
  NewRunListTop: Integer;
  RunListBottom: Integer;
begin
  if CurPageID = wpFinished then
  begin
    ShowGuide := not WizardForm.YesRadio.Visible;
    FirstLaunchNoteLabel.Visible := ShowGuide;
    FirstLaunchGuideLink.Visible := ShowGuide;
    if not ShowGuide then
      Exit;

    FirstLaunchNoteLabel.Left := WizardForm.FinishedLabel.Left;
    FirstLaunchNoteLabel.Width := WizardForm.FinishedLabel.Width;
    FirstLaunchNoteLabel.Top :=
      WizardForm.FinishedLabel.Top + WizardForm.FinishedLabel.Height + ScaleY(12);
    FirstLaunchNoteLabel.AdjustHeight;

    FirstLaunchGuideLink.Left := WizardForm.FinishedLabel.Left;
    FirstLaunchGuideLink.Top :=
      FirstLaunchNoteLabel.Top + FirstLaunchNoteLabel.Height + ScaleY(4);
    FirstLaunchGuideLink.WordWrap := False;
    FirstLaunchGuideLink.AutoSize := True;
    FirstLaunchGuideLink.Anchors := [akLeft, akTop];
    if FirstLaunchGuideLink.Width > WizardForm.FinishedLabel.Width then
    begin
      FirstLaunchGuideLink.AutoSize := False;
      FirstLaunchGuideLink.WordWrap := True;
      FirstLaunchGuideLink.Width := WizardForm.FinishedLabel.Width;
      FirstLaunchGuideLink.Anchors := [akLeft, akTop, akRight];
      FirstLaunchGuideLink.AdjustHeight;
    end;

    NewRunListTop :=
      FirstLaunchGuideLink.Top + FirstLaunchGuideLink.Height + ScaleY(12);
    if WizardForm.RunList.Visible and (NewRunListTop > WizardForm.RunList.Top) then
    begin
      RunListBottom := WizardForm.RunList.Top + WizardForm.RunList.Height;
      WizardForm.RunList.Top := NewRunListTop;
      if RunListBottom > NewRunListTop + ScaleY(20) then
        WizardForm.RunList.Height := RunListBottom - NewRunListTop
      else
        WizardForm.RunList.Height := ScaleY(20);
    end;
  end;
end;

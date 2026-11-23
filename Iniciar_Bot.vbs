' ==============================================================================
' Iniciar_Bot.vbs - Lanzador silencioso de ClashFarmerbot GUI
' Ejecuta gui.py usando el pythonw.exe del entorno virtual (.venv)
' sin abrir ninguna ventana de consola negra (0 flash, completamente windowless).
' ==============================================================================
Option Explicit

Dim objShell, objFSO, strScriptDir, strPythonw, strGuiPy, strCommand

Set objShell = CreateObject("WScript.Shell")
Set objFSO = CreateObject("Scripting.FileSystemObject")

' Obtener el directorio raiz del proyecto dinamicamente donde reside este script
strScriptDir = objFSO.GetParentFolderName(WScript.ScriptFullName)

' Ruta prioritaria al pythonw.exe del entorno virtual
strPythonw = strScriptDir & "\.venv\Scripts\pythonw.exe"
strGuiPy   = strScriptDir & "\gui.py"

' Si no existe pythonw.exe en .venv, probar pythonw en PATH como respaldo
If Not objFSO.FileExists(strPythonw) Then
    strPythonw = "pythonw.exe"
End If

' Construir comando con comillas para rutas con espacios
strCommand = """" & strPythonw & """ """ & strGuiPy & """"

' Establecer el directorio de trabajo en la raiz del proyecto
objShell.CurrentDirectory = strScriptDir

' Ejecutar: WindowStyle=0 (oculto sin consola), WaitOnReturn=False (asincrono)
objShell.Run strCommand, 0, False

Set objShell = Nothing
Set objFSO = Nothing

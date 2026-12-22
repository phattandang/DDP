' Keep Ubuntu running while the owner is logged in, with no window (docs/harvest.md).
' WSL stops a distro soon after its last client exits; the harvester and the organic recorder
' run inside it. Started at logon by the Windows task ddp-wsl-keepalive; ends at sign-out.
' Remove: Unregister-ScheduledTask -TaskName ddp-wsl-keepalive -Confirm:$false
' The loop starts a new client if this one dies (wsl --shutdown, a failed or slow start).
Set shell = CreateObject("WScript.Shell")
Do
  shell.Run "wsl.exe -d Ubuntu-24.04 --exec /usr/bin/sleep infinity", 0, True
  WScript.Sleep 30000
Loop

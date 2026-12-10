Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class Nt3 {
    [DllImport("ntdll.dll")] public static extern int NtQuerySystemInformation(int cls, IntPtr buf, int len, out int ret);
}
'@
$size = 16MB
$buf = [Runtime.InteropServices.Marshal]::AllocHGlobal($size)
$ret = 0
[void][Nt3]::NtQuerySystemInformation(22, $buf, $size, [ref]$ret)
$count = [Runtime.InteropServices.Marshal]::ReadInt32($buf)
$out = New-Object System.Collections.Generic.List[string]
foreach ($i in 0..($count - 1)) {
    $o = 8 + 40 * $i
    $tag = [uint32][Runtime.InteropServices.Marshal]::ReadInt32($buf, $o)
    $pa = [Runtime.InteropServices.Marshal]::ReadInt32($buf, $o + 4); $na = [Runtime.InteropServices.Marshal]::ReadInt32($buf, $o + 24)
    $out.Add(("{0},{1},{2}" -f $tag, $pa, $na))
}
[IO.File]::WriteAllLines('pooltags_order.csv', $out)
"wrote $count tags in the order the system returns them"
[Runtime.InteropServices.Marshal]::FreeHGlobal($buf)

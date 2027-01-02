using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Manga Remake")]
[assembly: AssemblyProduct("Manga Remake")]
[assembly: AssemblyVersion("2.0.0.0")]
[assembly: AssemblyFileVersion("2.0.0.0")]

static class Launcher {
    static bool HasBootGuiError(string eventsPath, DateTime started) {
        try {
            if (!File.Exists(eventsPath) || File.GetLastWriteTimeUtc(eventsPath) < started)
                return false;
            using (var fs = new FileStream(eventsPath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite)) {
                long offset = Math.Max(0, fs.Length - 65536);
                fs.Seek(offset, SeekOrigin.Begin);
                using (var reader = new StreamReader(fs, Encoding.UTF8))
                    return reader.ReadToEnd().Contains("\"gui_unhandled_exception\"");
            }
        } catch {
            return false;
        }
    }

    [STAThread]
    static int Main() {
        try {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            string python = Path.Combine(root, @"python\pythonw.exe");
            string boot = Path.Combine(root, "boot.py");
            foreach (string file in new string[] { python, boot })
                if (!File.Exists(file)) throw new IOException("请完整解压便携包，缺少文件 " + file);
            var info = new ProcessStartInfo(python, "-I -B -X utf8 \"" + boot + "\"");
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            DateTime started = DateTime.UtcNow;
            using (Process proc = Process.Start(info)) {
                if (proc == null)
                    throw new IOException("无法启动程序：" + python);
                if (proc.WaitForExit(3000) && proc.ExitCode != 0) {
                    string eventsPath = Path.Combine(root, @"logs\events.jsonl");
                    if (!HasBootGuiError(eventsPath, started)) {
                        MessageBox.Show(
                            "程序退出，错误码 " + proc.ExitCode + "。请运行 start-debug.cmd 查看详情。",
                            "Manga Remake",
                            MessageBoxButtons.OK,
                            MessageBoxIcon.Error
                        );
                    }
                    return proc.ExitCode;
                }
            }
            return 0;
        } catch (Exception error) {
            MessageBox.Show(error.Message, "Manga Remake", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}

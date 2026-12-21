// Read only. Short-lived process so a hung accessibility provider is killable.
// No voice input, script evaluation, writes or network access.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Windows.Automation;
using System.Web.Script.Serialization;

internal static class ScreenReader {
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("user32.dll")] static extern IntPtr GetForegroundWindow();
    static readonly ControlType[] Types = {
        ControlType.TabItem, ControlType.Button, ControlType.Hyperlink, ControlType.MenuItem,
        ControlType.RadioButton, ControlType.CheckBox, ControlType.ListItem, ControlType.TreeItem,
        ControlType.SplitButton, ControlType.ComboBox, ControlType.Edit, ControlType.DataItem,
        ControlType.HeaderItem, ControlType.Text, ControlType.Custom
    };

    [MTAThread]
    static int Main(string[] args) {
        try {
            SetProcessDpiAwarenessContext(new IntPtr(-4));
            Console.OutputEncoding = new System.Text.UTF8Encoding(false);
            var hwnd = new IntPtr(long.Parse(args[0]));
            int pid = int.Parse(args[1]);
            var root = AutomationElement.FromHandle(hwnd);
            if (root == null || root.Current.ProcessId != pid) return 2;
            var focus = AutomationElement.FocusedElement;
            if (focus != null && focus.Current.IsPassword) return 2;
            var cache = new CacheRequest();
            foreach (var prop in new[] { AutomationElement.NameProperty, AutomationElement.ControlTypeProperty,
                    AutomationElement.IsEnabledProperty, AutomationElement.IsOffscreenProperty,
                    AutomationElement.IsPasswordProperty, AutomationElement.BoundingRectangleProperty,
                    AutomationElement.RuntimeIdProperty, SelectionItemPattern.IsSelectedProperty })
                cache.Add(prop);
            cache.AutomationElementMode = AutomationElementMode.None;
            var conditions = new List<Condition>();
            foreach (var t in Types) {
                if (args[2] == "tabs" && t != ControlType.TabItem) continue;
                conditions.Add(new PropertyCondition(AutomationElement.ControlTypeProperty, t));
            }
            Condition condition = conditions.Count == 1 ? conditions[0] : new OrCondition(conditions.ToArray());
            var rows = new List<object>();
            using (cache.Activate()) {
                var elements = root.FindAll(TreeScope.Descendants, condition);
                foreach (AutomationElement element in elements) {
                    var c = element.Cached;
                    var r = c.BoundingRectangle;
                    if (c.IsOffscreen || !c.IsEnabled || c.IsPassword || r.IsEmpty ||
                        r.Width < 3 || r.Height < 3 || String.IsNullOrWhiteSpace(c.Name)) continue;
                    var id = element.GetCachedPropertyValue(AutomationElement.RuntimeIdProperty) as int[];
                    if (id == null) continue;
                    var name = c.Name.Length > 240 ? c.Name.Substring(0,240) : c.Name;
                    var role = c.ControlType.ProgrammaticName.Substring("ControlType.".Length).ToLowerInvariant();
                    var rect = new int[]{ (int)Math.Round(r.X), (int)Math.Round(r.Y),
                                         (int)Math.Round(r.Width), (int)Math.Round(r.Height) };
                    bool selected = true.Equals(element.GetCachedPropertyValue(SelectionItemPattern.IsSelectedProperty, true));
                    rows.Add(new { name, role, rect, id = String.Join(".",id), selected });
                    if (rows.Count >= 2500) break;
                }
            }
            Console.WriteLine(new JavaScriptSerializer().Serialize(rows));
            return 0;
        } catch (Exception ex) {
            Console.Error.WriteLine(ex.GetType().Name);
            return 3;
        }
    }
}

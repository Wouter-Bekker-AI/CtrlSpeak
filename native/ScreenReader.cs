// CtrlSpeak Windows UIA bridge. One snapshot or one explicitly selected operation.
// Adapts OpenSky app/controls/windows.js and Freefall clients/windows/src/uia.rs.
// MIT license and source revisions in packaging/THIRD_PARTY_NOTICES.md.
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
        ControlType.HeaderItem, ControlType.Text, ControlType.Custom, ControlType.Image,
        ControlType.Slider, ControlType.Document, ControlType.Spinner, ControlType.ScrollBar,
        ControlType.Menu, ControlType.MenuBar, ControlType.ToolBar, ControlType.Group
    };

  // Ignore UIA defaults. A missing pattern must never look like "off".
  static bool? State(AutomationElement element, string role) {
    if (role == "checkbox" || role == "button") {
      var value = element.GetCurrentPropertyValue(TogglePattern.ToggleStateProperty, true);
      if (value is ToggleState) {
        if ((ToggleState)value == ToggleState.On) return true;
        if ((ToggleState)value == ToggleState.Off) return false;
      }
    } else if (role == "radiobutton" || role == "tabitem" || role == "listitem") {
      return element.GetCurrentPropertyValue(SelectionItemPattern.IsSelectedProperty, true) as bool?;
    } else if (role == "menuitem" || role == "treeitem") {
      var value = element.GetCurrentPropertyValue(ExpandCollapsePattern.ExpandCollapseStateProperty, true);
      if (value is ExpandCollapseState) {
        if ((ExpandCollapseState)value == ExpandCollapseState.Expanded) return true;
        if ((ExpandCollapseState)value == ExpandCollapseState.Collapsed) return false;
      }
    }
    return null;
  }

    public class Request {
        public string id { get; set; }
        public string role { get; set; }
        public string name { get; set; }
        public int[] rect { get; set; }
        public string method { get; set; }
        public bool? state { get; set; }
        public string parent { get; set; }
        public string automation { get; set; }
        public string owner { get; set; }
    }

    static bool Available(AutomationElement el, AutomationProperty prop) {
        return true.Equals(el.GetCachedPropertyValue(prop, true));
    }

    static string Method(AutomationElement el, string role) {
        if ((role == "checkbox" || role == "button") &&
            Available(el, AutomationElement.IsTogglePatternAvailableProperty)) return "toggle";
        if ((role == "radiobutton" || role == "listitem") &&
            Available(el, AutomationElement.IsSelectionItemPatternAvailableProperty)) return "select";
        if (role == "button" && Available(el, AutomationElement.IsInvokePatternAvailableProperty))
            return "invoke";
        return "";
    }

    static string[] Interactions(AutomationElement el) {
        var list = new List<string>();
        if (Available(el, AutomationElement.IsInvokePatternAvailableProperty)) list.Add("invoke");
        if (Available(el, AutomationElement.IsTogglePatternAvailableProperty)) list.Add("toggle");
        if (Available(el, AutomationElement.IsSelectionItemPatternAvailableProperty)) list.Add("select");
        if (Available(el, AutomationElement.IsExpandCollapsePatternAvailableProperty)) list.Add("expand");
        if (Available(el, AutomationElement.IsRangeValuePatternAvailableProperty)) list.Add("adjust");
        if (Available(el, AutomationElement.IsScrollPatternAvailableProperty)) list.Add("scroll");
        if (Available(el, AutomationElement.IsValuePatternAvailableProperty)) list.Add("value");
        return list.ToArray();
    }

    static bool? CachedState(AutomationElement el, string role) {
        if (role == "checkbox" || role == "button") {
            var state = el.GetCachedPropertyValue(TogglePattern.ToggleStateProperty, true);
            if (ToggleState.On.Equals(state)) return true;
            if (ToggleState.Off.Equals(state)) return false;
        }
        if (role == "tabitem" || role == "radiobutton" || role == "listitem")
            return el.GetCachedPropertyValue(SelectionItemPattern.IsSelectedProperty, true) as bool?;
        if (role == "menuitem" || role == "treeitem") {
            var state = el.GetCachedPropertyValue(ExpandCollapsePattern.ExpandCollapseStateProperty, true);
            if (ExpandCollapseState.Expanded.Equals(state)) return true;
            if (ExpandCollapseState.Collapsed.Equals(state)) return false;
        }
        return null;
    }

    static int[] Box(System.Windows.Rect r) {
        return new int[] { (int)Math.Round(r.X), (int)Math.Round(r.Y),
                           (int)Math.Round(r.Width), (int)Math.Round(r.Height) };
    }

    static string Name(string value) {
        return String.IsNullOrWhiteSpace(value) ? "" : value.Substring(0, Math.Min(240, value.Length));
    }

    static string Role(ControlType type) {
        return type.ProgrammaticName.Substring("ControlType.".Length).ToLowerInvariant();
    }

    static readonly List<object> rows = new List<object>();
    static AutomationElement target;
    static Request request;
    static int visited;
    static bool truncated;
    static Stopwatch scanBudget;

    static void Visit(AutomationElement element, string parent, int depth, bool flat,
                      string owner = "", int sibling = 0, string layer = "") {
        if (++visited > 8000 || depth > 48 || rows.Count >= 2500 ||
            (scanBudget != null && scanBudget.ElapsedMilliseconds > 1500)) { truncated = true; return; }
        var c = element.Cached;
        if (c.IsPassword || !c.IsEnabled) return;
        var r = c.BoundingRectangle;
        var type = c.ControlType;
        string name = Name(c.Name), role = Role(type);
        string automation = Name(c.AutomationId), help = Name(c.HelpText);
        if (type == ControlType.Menu || type == ControlType.MenuBar) layer = "menu";
        if (type == ControlType.Window && (depth > 0 ||
            Available(element, WindowPattern.IsModalProperty))) layer = "dialog";
        var runtime = element.GetCachedPropertyValue(AutomationElement.RuntimeIdProperty) as int[];
        string id = runtime == null ? "" : String.Join(".", runtime);
        if (!c.IsOffscreen && !r.IsEmpty && r.Width >= 3 && r.Height >= 3 &&
                Array.IndexOf(Types, type) >= 0) {
            if (runtime != null) {
                var rect = Box(r);
                string method = Method(element, role);
                bool? state = CachedState(element, role);
                var actions = Interactions(element);
                rows.Add(new { name, role, rect, id, parent, state, method, selected = state == true,
                               automation, help, owner, sibling, depth, layer, actions,
                               focused = c.HasKeyboardFocus });
                if (request != null && request.id == id && request.role == role && request.name == name &&
                    request.parent == parent && request.owner == owner && request.automation == automation && request.method == method && request.state == state &&
                    Array.TrueForAll(new int[]{0,1,2,3}, i => request.rect[i] == rect[i])) {
                    if (target != null) throw new InvalidOperationException();
                    target = element;
                }
            }
        }
        if (flat) return;
        var children = element.CachedChildren;
        if (children == null) return;
        if (depth > 0 && name != "" && type != ControlType.Edit && type != ControlType.Text &&
            type != ControlType.Document && type != ControlType.TabItem) {
            parent = parent == "" ? name : parent + " / " + name;
            if (parent.Length > 240) parent = parent.Substring(parent.Length-240);
        }
        int index = 0;
        foreach (AutomationElement child in children) {
            Visit(child, parent, depth+1, false, id, index++, layer);
            if (truncated) break;
        }
    }

    static bool SameWindow(AutomationElement el, AutomationElement root, int pid) {
        if (el.Current.ProcessId == pid) return true;
        try {
            using (var proc = Process.GetProcessById(pid)) {
                if (!String.Equals(proc.ProcessName, "ApplicationFrameHost", StringComparison.OrdinalIgnoreCase))
                    return false;
            }
        } catch (Exception) {
            return false;
        }
        var walker = TreeWalker.ControlViewWalker;
        var node = el;
        for (int i = 0; i < 48 && node != null; i++) {
            if (Automation.Compare(node, root)) return true;
            node = walker.GetParent(node);
        }
        return false;
    }

    static bool Press(IntPtr hwnd, int pid, AutomationElement root) {
        if (target == null || truncated || GetForegroundWindow() != hwnd ||
            !SameWindow(target, root, pid) || target.Current.IsPassword || target.Current.IsOffscreen ||
            !target.Current.IsEnabled || Name(target.Current.Name) != request.name ||
            State(target, request.role) != request.state || Role(target.Current.ControlType) != request.role ||
            String.Join(".", target.GetRuntimeId()) != request.id) return false;
        var rect = Box(target.Current.BoundingRectangle);
        for (int i=0; i<4; ++i) if (rect[i] != request.rect[i]) return false;
        object pattern;
        if (request.method == "invoke" && target.TryGetCurrentPattern(InvokePattern.Pattern, out pattern))
            ((InvokePattern)pattern).Invoke();
        else if (request.method == "toggle" && target.TryGetCurrentPattern(TogglePattern.Pattern, out pattern))
            ((TogglePattern)pattern).Toggle();
        else if (request.method == "select" && target.TryGetCurrentPattern(SelectionItemPattern.Pattern, out pattern))
            ((SelectionItemPattern)pattern).Select();
        else return false;
        return true;
    }

    [MTAThread]
    static int Main(string[] args) {
        try {
            SetProcessDpiAwarenessContext(new IntPtr(-4));
            Console.OutputEncoding = new System.Text.UTF8Encoding(false);
            Console.InputEncoding = new System.Text.UTF8Encoding(false);
            var hwnd = new IntPtr(long.Parse(args[0]));
            int pid = int.Parse(args[1]);
            var root = AutomationElement.FromHandle(hwnd);
            if (root == null || root.Current.ProcessId != pid || root.Current.IsPassword) return 2;
            AutomationElement focus = null;
            try {
                focus = AutomationElement.FocusedElement;
                if (focus != null && focus.Current.IsPassword) return 2;
            } catch (ElementNotAvailableException) {
                focus = null;
            } catch (COMException) {
                focus = null;
            }
            var json = new JavaScriptSerializer();
            json.MaxJsonLength = 8388608;
            if (args[2] == "focus") {
                if (focus == null || GetForegroundWindow() != hwnd) return 3;
                Console.Write(json.Serialize(new {
                    id = String.Join(".", focus.GetRuntimeId()),
                    role = Role(focus.Current.ControlType)
                }));
                return 0;
            }
            if (args[2] == "activate") request = json.Deserialize<Request>(Console.ReadLine());
            var cache = new CacheRequest();
            foreach (var prop in new[] { AutomationElement.NameProperty, AutomationElement.ControlTypeProperty,
                    AutomationElement.AutomationIdProperty, AutomationElement.HelpTextProperty,
                    AutomationElement.IsRangeValuePatternAvailableProperty, AutomationElement.IsScrollPatternAvailableProperty,
                    AutomationElement.IsExpandCollapsePatternAvailableProperty, AutomationElement.IsValuePatternAvailableProperty,
                    WindowPattern.IsModalProperty, AutomationElement.IsEnabledProperty, AutomationElement.IsOffscreenProperty,
                    AutomationElement.IsPasswordProperty, AutomationElement.HasKeyboardFocusProperty,
                    AutomationElement.BoundingRectangleProperty,
                    AutomationElement.RuntimeIdProperty, SelectionItemPattern.IsSelectedProperty,
                    AutomationElement.IsTogglePatternAvailableProperty, AutomationElement.IsSelectionItemPatternAvailableProperty,
                    AutomationElement.IsInvokePatternAvailableProperty, TogglePattern.ToggleStateProperty,
                    ExpandCollapsePattern.ExpandCollapseStateProperty })
                cache.Add(prop);
            if (request == null) cache.AutomationElementMode = AutomationElementMode.None;
            if (args[2] == "tabs") {
                using (cache.Activate()) {
                    var tabs = root.FindAll(TreeScope.Descendants, new PropertyCondition(
                                            AutomationElement.ControlTypeProperty, ControlType.TabItem));
                    foreach (AutomationElement tab in tabs) Visit(tab, "", 0, true);
                }
            } else {
                cache.TreeScope = TreeScope.Subtree;
                cache.TreeFilter = Automation.ControlViewCondition;
                scanBudget = Stopwatch.StartNew();
                Visit(root.GetUpdatedCache(cache), "", 0, false);
            }
            if (request != null) return Press(hwnd, pid, root) ? 0 : 4;
            Console.WriteLine(json.Serialize(rows));
            return 0;
        } catch (Exception ex) {
            Console.Error.WriteLine(ex.GetType().Name);
            return 3;
        }
    }
}

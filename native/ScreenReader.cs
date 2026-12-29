// CtrlSpeak Windows UIA bridge. Supports legacy one-shot CLI and persistent NDJSON `serve` mode.
// Adapts OpenSky app/controls/windows.js and Freefall clients/windows/src/uia.rs.
// MIT license and source revisions in packaging/THIRD_PARTY_NOTICES.md.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using System.Windows;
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

    public class ServeCommand {
        public string op { get; set; }
        public long hwnd { get; set; }
        public int pid { get; set; }
        public int x { get; set; }
        public int y { get; set; }
        public Request request { get; set; }
    }

    static bool Available(AutomationElement el, AutomationProperty prop) {
        return true.Equals(el.GetCachedPropertyValue(prop, true));
    }

    static bool AvailableCurrent(AutomationElement el, AutomationProperty prop) {
        return true.Equals(el.GetCurrentPropertyValue(prop, true));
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

    static string MethodCurrent(AutomationElement el, string role) {
        if ((role == "checkbox" || role == "button") &&
            AvailableCurrent(el, AutomationElement.IsTogglePatternAvailableProperty)) return "toggle";
        if ((role == "radiobutton" || role == "listitem") &&
            AvailableCurrent(el, AutomationElement.IsSelectionItemPatternAvailableProperty)) return "select";
        if (role == "button" && AvailableCurrent(el, AutomationElement.IsInvokePatternAvailableProperty))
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

    static int[] Box(Rect r) {
        return new int[] { (int)Math.Round(r.X), (int)Math.Round(r.Y),
                           (int)Math.Round(r.Width), (int)Math.Round(r.Height) };
    }

    static string Name(string value) {
        return String.IsNullOrWhiteSpace(value) ? "" : value.Substring(0, Math.Min(240, value.Length));
    }

    static string Role(ControlType type) {
        return type.ProgrammaticName.Substring("ControlType.".Length).ToLowerInvariant();
    }

    static CacheRequest BuildCache(bool fullElements) {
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
        cache.AutomationElementMode = fullElements ? AutomationElementMode.Full : AutomationElementMode.None;
        return cache;
    }

    static readonly List<object> rows = new List<object>();
    static AutomationElement target;
    static Request request;
    static int visited;
    static bool truncated;
    static Stopwatch scanBudget;

    static void ResetState(Request req) {
        rows.Clear();
        target = null;
        request = req;
        visited = 0;
        truncated = false;
        scanBudget = Stopwatch.StartNew();
    }

    static void RecordElement(AutomationElement element, string parent, int depth,
                              string owner, int sibling, string layer,
                              out string id, out string name, out ControlType type, out bool skipChildren) {
        var c = element.Cached;
        id = "";
        name = "";
        type = c.ControlType;
        skipChildren = false;
        if (c.IsPassword || !c.IsEnabled) { skipChildren = true; return; }
        var r = c.BoundingRectangle;
        name = Name(c.Name);
        string role = Role(type);
        string automation = Name(c.AutomationId), help = Name(c.HelpText);
        var runtime = element.GetCachedPropertyValue(AutomationElement.RuntimeIdProperty) as int[];
        id = runtime == null ? "" : String.Join(".", runtime);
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
                    request.parent == parent && request.owner == owner && request.automation == automation &&
                    request.method == method && request.state == state &&
                    Array.TrueForAll(new int[]{0,1,2,3}, i => request.rect[i] == rect[i])) {
                    if (target != null) throw new InvalidOperationException();
                    target = element;
                }
            }
        }
    }

    static void VisitFlat(AutomationElement element) {
        if (++visited > 8000 || rows.Count >= 2500 ||
            (scanBudget != null && scanBudget.ElapsedMilliseconds > 1500)) { truncated = true; return; }
        string id, name;
        ControlType type;
        bool skip;
        RecordElement(element, "", 0, "", 0, "", out id, out name, out type, out skip);
    }

    static void VisitSubtree(AutomationElement element, string parent, int depth,
                             string owner, int sibling, string layer) {
        if (++visited > 8000 || depth > 48 || rows.Count >= 2500 ||
            (scanBudget != null && scanBudget.ElapsedMilliseconds > 1500)) { truncated = true; return; }
        string id, name;
        ControlType type;
        bool skip;
        try {
            var c = element.Cached;
            if (c.ControlType == ControlType.Menu || c.ControlType == ControlType.MenuBar) layer = "menu";
            if (c.ControlType == ControlType.Window && (depth > 0 ||
                Available(element, WindowPattern.IsModalProperty))) layer = "dialog";
            RecordElement(element, parent, depth, owner, sibling, layer, out id, out name, out type, out skip);
        } catch (ElementNotAvailableException) {
            return;
        } catch (COMException) {
            return;
        }
        if (skip) return;
        AutomationElementCollection children;
        try {
            children = element.CachedChildren;
        } catch (ElementNotAvailableException) {
            return;
        } catch (COMException) {
            return;
        }
        if (children == null) return;
        string nextParent = parent;
        if (depth > 0 && name != "" && type != ControlType.Edit && type != ControlType.Text &&
            type != ControlType.Document && type != ControlType.TabItem) {
            nextParent = parent == "" ? name : parent + " / " + name;
            if (nextParent.Length > 240) nextParent = nextParent.Substring(nextParent.Length - 240);
        }
        int index = 0;
        foreach (AutomationElement child in children) {
            VisitSubtree(child, nextParent, depth + 1, id, index++, layer);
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

    static bool ExactMatchesRequest(AutomationElement el, AutomationElement root, int pid, Request req) {
        if (el == null || req == null) return false;
        try {
            if (!SameWindow(el, root, pid)) return false;
            var cur = el.Current;
            if (cur.IsPassword || cur.IsOffscreen || !cur.IsEnabled) return false;
            string role = Role(cur.ControlType);
            if (role != req.role || Name(cur.Name) != req.name) return false;
            if (String.Join(".", el.GetRuntimeId()) != req.id) return false;
            if (State(el, req.role) != req.state) return false;
            var rect = Box(cur.BoundingRectangle);
            for (int i = 0; i < 4; ++i) if (rect[i] != req.rect[i]) return false;
            return true;
        } catch (Exception) {
            return false;
        }
    }

    static AutomationElement FindByPoint(AutomationElement root, int pid, Request req) {
        if (req == null || req.rect == null || req.rect.Length != 4) return null;
        try {
            double cx = req.rect[0] + req.rect[2] / 2.0;
            double cy = req.rect[1] + req.rect[3] / 2.0;
            var node = AutomationElement.FromPoint(new Point(cx, cy));
            var walker = TreeWalker.ControlViewWalker;
            for (int i = 0; i < 8 && node != null; i++) {
                if (ExactMatchesRequest(node, root, pid, req)) return node;
                if (Automation.Compare(node, root)) break;
                node = walker.GetParent(node);
            }
        } catch (Exception) {
        }
        return null;
    }

    static List<object> ProbePoint(AutomationElement root, int pid, int x, int y) {
        var found = new List<object>();
        try {
            var node = AutomationElement.FromPoint(new Point(x, y));
            var walker = TreeWalker.ControlViewWalker;
            for (int i = 0; i < 8 && node != null; i++) {
                // A protected leaf must not fall through to an ordinary ancestor.
                var cur = node.Current;
                if (cur.IsPassword) return null;
                if (SameWindow(node, root, pid)) {
                    if (cur.IsEnabled && !cur.IsOffscreen) {
                        var r = cur.BoundingRectangle;
                        var runtime = node.GetRuntimeId();
                        if (!r.IsEmpty && runtime != null) {
                            string role = Role(cur.ControlType);
                            string id = String.Join(".", runtime);
                            string name = Name(cur.Name);
                            string automation = Name(cur.AutomationId);
                            string help = Name(cur.HelpText);
                            bool? state = State(node, role);
                            string method = MethodCurrent(node, role);
                            found.Add(new {
                                id, role, name, rect = Box(r), state, method,
                                selected = state == true, automation, help,
                                focused = cur.HasKeyboardFocus
                            });
                        }
                    }
                }
                if (Automation.Compare(node, root)) break;
                node = walker.GetParent(node);
            }
        } catch (Exception) {
        }
        return found;
    }

    static bool Press(IntPtr hwnd, int pid, AutomationElement root, AutomationElement candidate) {
        if (candidate == null || GetForegroundWindow() != hwnd ||
            !ExactMatchesRequest(candidate, root, pid, request)) return false;
        object pattern;
        if (request.method == "invoke" && candidate.TryGetCurrentPattern(InvokePattern.Pattern, out pattern))
            ((InvokePattern)pattern).Invoke();
        else if (request.method == "toggle" && candidate.TryGetCurrentPattern(TogglePattern.Pattern, out pattern))
            ((TogglePattern)pattern).Toggle();
        else if (request.method == "select" && candidate.TryGetCurrentPattern(SelectionItemPattern.Pattern, out pattern))
            ((SelectionItemPattern)pattern).Select();
        else return false;
        return true;
    }

    static int Execute(string op, IntPtr hwnd, int pid, Request req, int px, int py, out object data) {
        data = null;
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
        if (op == "focus") {
            if (focus == null || GetForegroundWindow() != hwnd) return 3;
            data = new {
                id = String.Join(".", focus.GetRuntimeId()),
                role = Role(focus.Current.ControlType)
            };
            return 0;
        }
        if (op == "probe") {
            data = ProbePoint(root, pid, px, py);
            return data == null ? 2 : 0;
        }
        ResetState(req);
        if (op == "activate") {
            // Fast path: locate exact target via FromPoint (~10 ms vs full tree scan).
            var direct = FindByPoint(root, pid, req);
            if (direct != null) return Press(hwnd, pid, root, direct) ? 0 : 4;
            var cache = BuildCache(true);
            cache.TreeScope = TreeScope.Subtree;
            cache.TreeFilter = Automation.ControlViewCondition;
            VisitSubtree(root.GetUpdatedCache(cache), "", 0, "", 0, "");
            if (truncated) return 4;
            return Press(hwnd, pid, root, target) ? 0 : 4;
        }
        if (op == "tabs") {
            var cache = BuildCache(false);
            using (cache.Activate()) {
                var tabs = root.FindAll(TreeScope.Descendants, new PropertyCondition(
                                        AutomationElement.ControlTypeProperty, ControlType.TabItem));
                foreach (AutomationElement tab in tabs) VisitFlat(tab);
            }
            data = rows;
            return 0;
        }
        // Single-COM-call cached subtree fetch (AutomationElementMode.None) avoids
        // per-node cross-process round-trips on busy Qt/Chrome UI threads.
        var subtreeCache = BuildCache(false);
        subtreeCache.TreeScope = TreeScope.Subtree;
        subtreeCache.TreeFilter = Automation.ControlViewCondition;
        VisitSubtree(root.GetUpdatedCache(subtreeCache), "", 0, "", 0, "");
        data = rows;
        return 0;
    }

    static int Serve(JavaScriptSerializer json) {
        const int IdleTimeoutMs = 60000;
        while (true) {
            var readTask = Task.Run(() => Console.In.ReadLine());
            if (!readTask.Wait(IdleTimeoutMs)) return 0;
            string line = readTask.Result;
            if (line == null) return 0;
            line = line.Trim();
            if (line.Length == 0) continue;
            try {
                var cmd = json.Deserialize<ServeCommand>(line);
                if (cmd == null || String.IsNullOrEmpty(cmd.op)) {
                    Console.WriteLine(json.Serialize(new { ok = false, code = 3, error = "invalid" }));
                    Console.Out.Flush();
                    continue;
                }
                if (cmd.op == "quit") return 0;
                object data;
                int code = Execute(cmd.op, new IntPtr(cmd.hwnd), cmd.pid, cmd.request, cmd.x, cmd.y, out data);
                if (code == 0)
                    Console.WriteLine(json.Serialize(new { ok = true, code = 0, data }));
                else
                    Console.WriteLine(json.Serialize(new { ok = false, code, error = "failed" }));
                Console.Out.Flush();
            } catch (Exception ex) {
                Console.WriteLine(json.Serialize(new { ok = false, code = 3, error = ex.GetType().Name }));
                Console.Out.Flush();
            }
        }
    }

    // A one-shot child, deliberately separate from the persistent UIA pipe.
    // Use the Windows desktop voice tokens only. No cloud speech, file or XML mode.
    static int SpeakLocal(bool test) {
        string line = Console.In.ReadToEnd().Trim();
        if (line.Length == 0 || line.Length > 2400 || line.IndexOfAny(new[] { '<', '>', '\0' }) >= 0) return 5;
        dynamic voice = Activator.CreateInstance(Type.GetTypeFromProgID("SAPI.SpVoice", true));
        dynamic tokens = voice.GetVoices("", "");
        const string location = @"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\";
        bool found = false;
        for (int i = 0; i < tokens.Count; ++i) {
            dynamic token = tokens.Item(i);
            string id = (string)token.Id;
            if (!id.StartsWith(location + "TTS_MS_", StringComparison.OrdinalIgnoreCase) &&
                !id.StartsWith(location + "MSTTS_V", StringComparison.OrdinalIgnoreCase)) continue;
            voice.Voice = token;
            found = true;
            break;
        }
        if (!found) return 6;
        dynamic memory = null;
        if (test) {
            memory = Activator.CreateInstance(Type.GetTypeFromProgID("SAPI.SpMemoryStream", true));
            voice.AudioOutputStream = memory;
        }
        const int SVSFIsNotXML = 16;
        voice.Speak(line, SVSFIsNotXML);
        if (test) {
            byte[] pcm = (byte[])memory.GetData();
            if (pcm == null || pcm.Length < 1000) return 7;
            Console.WriteLine(pcm.Length);
        }
        return 0;
    }

    [MTAThread]
    static int Main(string[] args) {
        try {
            SetProcessDpiAwarenessContext(new IntPtr(-4));
            Console.OutputEncoding = new System.Text.UTF8Encoding(false);
            Console.InputEncoding = new System.Text.UTF8Encoding(false);
            if (args.Length == 1 && (args[0] == "speak" || args[0] == "speak-test"))
                return SpeakLocal(args[0] == "speak-test");
            var json = new JavaScriptSerializer();
            json.MaxJsonLength = 8388608;
            if (args.Length >= 1 && args[0] == "serve") {
                return Serve(json);
            }
            var hwnd = new IntPtr(long.Parse(args[0]));
            int pid = int.Parse(args[1]);
            string op = args[2];
            Request req = op == "activate" ? json.Deserialize<Request>(Console.ReadLine()) : null;
            int px = args.Length >= 5 ? int.Parse(args[3]) : 0;
            int py = args.Length >= 5 ? int.Parse(args[4]) : 0;
            object data;
            int code = Execute(op, hwnd, pid, req, px, py, out data);
            if (code != 0) return code;
            if (op == "focus") Console.Write(json.Serialize(data));
            else if (op != "activate") Console.WriteLine(json.Serialize(data));
            return 0;
        } catch (Exception ex) {
            Console.Error.WriteLine(ex.GetType().Name);
            return 3;
        }
    }
}

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ColumnLayout {
    id: card
    required property var backend
    readonly property var s: backend ? backend.state : ({})
    readonly property var cmd: s.commands || ({})
    readonly property var ai: cmd.ai || ({})
    readonly property bool active: !!cmd.enabled && !cmd.busy && !!s.commandsSupported
    readonly property bool online: !!ai.connected
    readonly property bool saved: !!s.decisionSaved
    readonly property bool vaultError: !!s.decisionVaultError
    readonly property bool needsKey: !online && !saved && !vaultError
    readonly property var limits: [1, 5, 10]
    readonly property int currentCap: online ? ai.cap : (s.decisionCap || 1)
    readonly property bool hasCli: !!s.cliPath
    readonly property bool canSetup: !!s.commandsSupported && !s.googleBusy && !cmd.busy
    spacing: 13
    onVisibleChanged: {
        if (!visible) secret.clear()
        else if (backend) backend.rescanGoogle()
    }
    onOnlineChanged: {
        sharing.checked = !!ai.share
        cap.currentIndex = limits.indexOf(currentCap)
    }
    onCurrentCapChanged: cap.currentIndex = limits.indexOf(currentCap)
    onActiveChanged: if (!active) secret.clear()

    Label {
        Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
        text: !card.s.commandsSupported ? "Voice integrations require the Windows client. Local workflows are available here."
            : !card.cmd.enabled ? "Start assistant or Commands only to use Google AI. You can save Helium now."
            : "Assist, Find and Plan can use Google. Screen sharing needs its own permission under Controls."
    }
    GlassCard {
        Layout.fillWidth: true; implicitHeight: box.implicitHeight + 34; tint: "#E7EFFF"
        ColumnLayout {
            id: box; anchors.fill: parent; anchors.margins: 17; spacing: 8
            RowLayout {
                Layout.fillWidth: true
                Label { text: "Gemini Decision 2"; color: Theme.text; font.pixelSize: 18; font.bold: true }
                Item { Layout.fillWidth: true }
                Label { text: card.saved ? (card.online ? "SAVED · ON" : "SAVED · OFF") : card.online ? "SESSION ON" : "OFF"; color: card.online ? Theme.success : Theme.muted; font.bold: true; font.pixelSize: 11 }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: "Decision 2 matches commands. Selecting Gemini for autonomous tasks sends screen context to Gemini 3.5 Flash-Lite and can incur API charges."
            }
            RowLayout {
                visible: card.needsKey || card.online
                Layout.fillWidth: true; spacing: 8
                TextField {
                    id: secret; objectName: "decisionKey"; Layout.fillWidth: true; visible: card.needsKey
                    echoMode: TextInput.Password; inputMethodHints: Qt.ImhSensitiveData | Qt.ImhNoPredictiveText
                    enabled: card.active; maximumLength: 256
                    placeholderText: "Google AI Studio key"; color: Theme.text; implicitHeight: 40
                    leftPadding: 11
                    background: Rectangle { color: "white"; radius: 10; border.color: secret.activeFocus ? Theme.accent : Theme.outline }
                }
                Label { visible: card.online; Layout.fillWidth: true; text: card.saved ? "Saved on this PC" : "Using a temporary key"; color: Theme.text }
                Label { text: "Monthly limit"; color: Theme.muted }
                GlassComboBox {
                    id: cap; objectName: "decisionCap"; Layout.preferredWidth: 94; model: ["$1", "$5", "$10"]
                    enabled: card.active
                }
            }
            GlassCheck {
                id: remember; objectName: "rememberDecision"; Layout.fillWidth: true
                visible: card.needsKey; enabled: card.active; checked: true
                text: "Remember the key and limit in Windows Credential Manager for future Commands sessions."
            }
            GlassCheck {
                id: sharing; objectName: "shareLabels"; Layout.fillWidth: true; visible: card.needsKey || card.online; enabled: card.active
                text: "Send the request and filtered labels when local matching misses. Up to 32 controls with group names for Assistant, or 60 labels for Find. Screenshots have a separate switch."
                onVisibleChanged: if (!visible) checked = !!card.ai.share
            }
            Label {
                Layout.fillWidth: true; visible: card.online; wrapMode: Text.Wrap; color: Theme.text
                text: (card.ai.share ? "Control label sharing on" : "Command text only") + "   ·   " + (card.ai.calls || 0) +
                      " calls   ·   $" + (card.ai.cost || "0") + " / $" + (card.ai.cap || 1) + " estimated, UTC " + (card.ai.month || "")
            }
            Label {
                visible: card.online && !!card.ai.last
                text: "Last selection   " + (card.ai.last || ""); color: Theme.accent; font.bold: true
            }
            RowLayout {
                Layout.fillWidth: true; spacing: 8
                GlassButton { text: "Get API key"; onClicked: card.backend.googleHelp("key") }
                GlassButton { text: "Pro credits"; onClicked: card.backend.googleHelp("credits") }
                Item { Layout.fillWidth: true }
                GlassButton {
                    objectName: "forgetDecision"; text: "Forget key"; danger: true
                    visible: !card.needsKey; enabled: !!card.s.commandsSupported && !card.cmd.busy
                    onClicked: card.backend.forgetDecision()
                }
                GlassButton {
                    objectName: "enableDecision"; primary: true
                    text: card.vaultError ? "Retry" : card.online ? "Apply" : card.saved ? "Use saved key"
                          : remember.checked ? "Save & enable" : "Use this session"
                    enabled: card.vaultError || (card.active && (card.online
                             ? card.currentCap !== card.limits[cap.currentIndex] || sharing.checked !== card.ai.share
                             : card.saved || !!secret.text.trim()))
                    onClicked: {
                        if (card.vaultError) card.backend.retryDecision()
                        else if (card.backend.configureDecision(secret.text.trim(), card.limits[cap.currentIndex],
                                                                 sharing.checked, remember.checked)) secret.clear()
                    }
                }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: (card.s.decisionStatus ? card.s.decisionStatus + " " : "") +
                      "Local estimate per million tokens · Decision 2 $0.10 input · Optional vision $0.30 input / $2.50 output. Google credit balance unavailable."
            }
        }
    }
    GlassCard {
        Layout.fillWidth: true; implicitHeight: cli.implicitHeight + 36
        ColumnLayout {
            id: cli; anchors.fill: parent; anchors.margins: 18; spacing: 9
            RowLayout {
                Layout.fillWidth: true
                Label { text: "Helium planner"; color: Theme.text; font.pixelSize: 18; font.bold: true }
                Item { Layout.fillWidth: true }
                Label {
                    objectName: "heliumStatus"
                    text: card.cmd.helium ? "SAVED · ON" : card.s.heliumSaved ? (card.s.googleBusy ? "CHECKING…" : card.cmd.enabled ? "SAVED · OFF" : "SAVED") : card.s.googleReady ? "SIGNED IN" : card.hasCli ? "CLI FOUND" : "OFF"
                    font.pixelSize: 11; font.bold: true; color: card.cmd.helium || card.s.googleReady ? Theme.success : Theme.muted
                }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: "Helium uses your Antigravity account and quota. This PC remembers your choice and checks sign-in when you start Assistant or Commands."
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted; textFormat: Text.PlainText
                text: !card.s.commandsSupported ? "CLI setup requires Windows."
                    : card.hasCli ? card.s.cliPath
                    : "Install Google’s Antigravity CLI (310 MiB) for your Windows account, then sign in through your browser. Your PATH stays unchanged."
            }
            RowLayout {
                Layout.fillWidth: true; spacing: 7
                GlassButton {
                    objectName: "setupGoogle"
                    text: card.s.googleBusy ? "Working…" : card.hasCli ? "Set up CLI" : "Install & sign in"
                    visible: !card.s.googleReady
                    primary: true; enabled: card.canSetup
                    onClicked: card.backend.setupGoogle()
                }
                GlassButton {
                    objectName: "rescanGoogle"; text: "Rescan"
                    enabled: card.canSetup
                    onClicked: card.backend.rescanGoogle()
                }
                GlassButton {
                    text: "Switch account"; visible: !!card.s.googleReady; enabled: card.canSetup
                    onClicked: card.backend.googleLogin(true)
                }
                GlassButton {
                    objectName: "checkGoogle"; text: "Check login"; visible: card.hasCli
                    enabled: card.canSetup
                    onClicked: card.backend.googleLogin(false)
                }
                Item { Layout.fillWidth: true }
                GlassButton {
                    objectName: "enableHelium"
                    text: card.s.heliumSaved ? "Disable Helium" : card.cmd.enabled ? "Enable Helium" : "Save Helium"
                    primary: !!card.s.googleReady && !card.s.heliumSaved
                    enabled: card.s.heliumSaved ? !card.cmd.busy : (card.canSetup && !!card.s.googleReady)
                    onClicked: card.backend.enablePlanner(!card.s.heliumSaved)
                }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.accent
                visible: !!card.s.googleStatus; text: card.s.googleStatus || ""
            }
            Label {
                visible: !!card.s.commandsSupported
                text: "<a href='cli'>Installation help</a>"
                linkColor: Theme.muted; font.pixelSize: 12
                onLinkActivated: card.backend.googleHelp("cli")
            }
        }
    }
}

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
    readonly property bool hasCli: !!s.cliPath
    spacing: 13
    onVisibleChanged: if (!visible) secret.clear()
    onActiveChanged: if (!active) secret.clear()

    Label {
        Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
        text: !card.s.commandsSupported ? "Voice integrations require the Windows client. Local workflows are available here."
            : !card.cmd.enabled ? "First enable this session under Controls. Google features are optional."
            : "Only Assist, Find and Plan can use Google. Never speak sensitive details. Normal dictation stays separate."
    }
    GlassCard {
        Layout.fillWidth: true; implicitHeight: box.implicitHeight + 34; tint: "#E7EFFF"
        ColumnLayout {
            id: box; anchors.fill: parent; anchors.margins: 17; spacing: 8
            RowLayout {
                Layout.fillWidth: true
                Label { text: "Gemini Decision 2"; color: Theme.text; font.pixelSize: 18; font.bold: true }
                Item { Layout.fillWidth: true }
                Label { text: card.online ? "SESSION ON" : "OFF"; color: card.online ? Theme.success : Theme.muted; font.bold: true; font.pixelSize: 11 }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: "Try “Assist, make this page bigger”. Google receives the command text after local matching misses. API usage may be billed."
            }
            RowLayout {
                visible: !card.online
                Layout.fillWidth: true; spacing: 8
                TextField {
                    id: secret; objectName: "decisionKey"; Layout.fillWidth: true
                    echoMode: TextInput.Password; inputMethodHints: Qt.ImhSensitiveData | Qt.ImhNoPredictiveText
                    enabled: card.active; maximumLength: 256
                    placeholderText: "AI Studio key · session only"; color: Theme.text; implicitHeight: 40
                    leftPadding: 11
                    background: Rectangle { color: "white"; radius: 10; border.color: secret.activeFocus ? Theme.accent : Theme.outline }
                }
                Label { text: "Monthly limit"; color: Theme.muted }
                GlassComboBox {
                    id: cap; Layout.preferredWidth: 94; model: ["$1", "$5", "$10"]
                    enabled: card.active
                }
            }
            GlassCheck {
                id: sharing; Layout.fillWidth: true; visible: !card.online; enabled: card.active
                text: "Also let Find send up to 60 filtered control labels when a local match fails. No screenshots."
                onVisibleChanged: if (!visible) checked = false
            }
            Label {
                Layout.fillWidth: true; visible: card.online; wrapMode: Text.Wrap; color: Theme.text
                text: (card.ai.share ? "Find label sharing on" : "Command text only") + "   ·   " + (card.ai.calls || 0) +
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
                    objectName: "enableDecision"; text: card.online ? "Forget key" : "Use this session"
                    primary: !card.online; enabled: card.online || (card.active && !!secret.text.trim())
                    onClicked: {
                        card.backend.configureDecision(card.online ? "" : secret.text.trim(), [1,5,10][cap.currentIndex], sharing.checked)
                        secret.clear()
                    }
                }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: (card.s.decisionStatus ? card.s.decisionStatus + " " : "") +
                      "Limit applies to this profile at $0.10 per million input tokens. It cannot check your Google credit balance."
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
                Label { text: card.cmd.helium ? "SESSION ON" : "OFF"; font.pixelSize: 11; font.bold: true; color: card.cmd.helium ? Theme.success : Theme.muted }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: "Say “Plan the next tab with larger text”. Antigravity can propose up to five steps from the goal text. It uses its own account, history and quota. Check Pro sign-in and turn off AI credit overages in the CLI."
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.WrapAnywhere; color: Theme.muted; textFormat: Text.PlainText
                text: card.hasCli ? card.s.cliPath : "Install the official Antigravity CLI on your PATH, then restart CtrlSpeak."
            }
            RowLayout {
                Layout.fillWidth: true; spacing: 7
                GlassButton { text: "CLI setup"; onClicked: card.backend.googleHelp("cli") }
                GlassButton {
                    text: "Sign in"; enabled: card.hasCli && !!card.s.commandsSupported && !card.s.googleBusy && !card.cmd.busy
                    onClicked: card.backend.googleLogin(true)
                }
                GlassButton {
                    text: "Check login"; enabled: card.hasCli && !!card.s.commandsSupported && !card.s.googleBusy && !card.cmd.busy
                    onClicked: card.backend.googleLogin(false)
                }
                Item { Layout.fillWidth: true }
                GlassButton {
                    text: card.cmd.helium ? "Disable" : "Enable Helium"; primary: !card.cmd.helium
                    enabled: !!card.cmd.helium || (card.active && !!card.s.googleReady && !card.s.googleBusy)
                    onClicked: card.backend.enablePlanner(!card.cmd.helium)
                }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.accent
                visible: !!card.s.googleStatus; text: card.s.googleStatus || ""
            }
        }
    }
}

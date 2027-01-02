import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

FocusScope {
    id: panel
    width: 408
    height: Math.min(756, content.implicitHeight + 100)
    required property var backend
    property var s: backend ? backend.state : ({})
    readonly property var cmd: s.commands || ({})
    readonly property string agentHotkeyLabel: {
        var id = s.agentBarHotkey !== undefined ? String(s.agentBarHotkey) : "ctrl+space"
        var choices = s.agentBarHotkeyChoices || []
        for (var i = 0; i < choices.length; ++i) {
            if (choices[i].id === id) return choices[i].label
        }
        if (id === "ctrl+space") return "Ctrl + Space"
        if (id === "alt+space") return "Alt + Space"
        return id ? id.toUpperCase() : ""
    }
    readonly property bool agentAvailable: !!s.commandsSupported && !!s.clientEnabled && !cmd.busy
    focus: true
    Keys.onEscapePressed: backend.action("hide")
    Accessible.name: "CtrlSpeak quick panel"

    Rectangle {
        anchors.fill: parent; radius: 23; border.width: 1; border.color: "#d2dcf5"
        gradient: Gradient {
            GradientStop { position: 0; color: "#fcfdff" }
            GradientStop { position: 0.65; color: "#f2f5ff" }
            GradientStop { position: 1; color: "#e8eeff" }
        }
    }
    RowLayout {
        id: header
        x: 22; y: 20; width: parent.width - 44; spacing: 10
        Image {
            source: "../../assets/aurora/microphone-tile.png"
            Layout.preferredWidth: 42; Layout.preferredHeight: 42
            fillMode: Image.PreserveAspectFit; mipmap: true
        }
        ColumnLayout {
            spacing: 1
            Text { text: "CtrlSpeak"; font.family: Theme.fontFamily; font.pixelSize: 20; font.weight: Font.Bold; color: Theme.text }
            Text { text: "AURORA GLASS  /  " + (panel.s.version || "0.16.0"); font.family: Theme.fontFamily; font.pixelSize: 9; color: Theme.muted }
        }
        Item { Layout.fillWidth: true }
        GlassButton {
            objectName: "hidePanelButton"
            text: "Hide"; implicitWidth: 70; implicitHeight: 34
            Accessible.name: "Hide quick panel"
            onClicked: backend.action("hide")
        }
    }
    ScrollView {
        anchors.top: header.bottom; anchors.topMargin: 14
        anchors.left: parent.left; anchors.leftMargin: 22
        anchors.right: parent.right; anchors.rightMargin: 22
        anchors.bottom: parent.bottom; anchors.bottomMargin: 16
        clip: true
        ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
        contentWidth: availableWidth
        ColumnLayout {
            id: content
            width: parent.width
            spacing: 10
            GlassCard {
                Layout.fillWidth: true
                implicitHeight: statusColumn.implicitHeight + 30
                ColumnLayout {
                    id: statusColumn
                    x: 16; y: 15; width: parent.width - 32; spacing: 7
                    RowLayout {
                        Rectangle {
                            width: 7; height: 7; radius: 4
                            color: panel.s.sessionMuted ? Theme.warning : panel.s.phase === "error" ? Theme.error : Theme.accent
                        }
                        Text {
                            Layout.fillWidth: true
                            text: panel.s.title || "Ready to dictate"
                            font.family: Theme.fontFamily; font.pixelSize: 18; font.weight: Font.DemiBold
                            color: panel.s.sessionMuted ? Theme.warning : Theme.text
                            wrapMode: Text.WordWrap
                        }
                    }
                    Text {
                        Layout.fillWidth: true; text: panel.s.detail || "Your voice, wherever you work."
                        font.family: Theme.fontFamily; font.pixelSize: 11; color: Theme.muted
                        wrapMode: Text.WordWrap; maximumLineCount: 3; elide: Text.ElideRight
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            Layout.fillWidth: true; text: panel.s.microphone || "System microphone"
                            font.family: Theme.fontFamily; font.pixelSize: 11; color: Theme.muted; elide: Text.ElideRight
                        }
                        Text {
                            text: panel.s.sessionMuted ? "MUTED" : Math.round(panel.s.micLevel || 0) + " / 100"
                            font.family: Theme.fontFamily; font.pixelSize: 11; font.weight: Font.DemiBold
                            color: panel.s.sessionMuted ? Theme.warning : Theme.text
                        }
                    }
                }
            }
            GlassCard {
                Layout.fillWidth: true
                tint: "#E8F1FF"
                implicitHeight: agentColumn.implicitHeight + 22
                ColumnLayout {
                    id: agentColumn
                    x: 14; y: 11; width: parent.width - 28; spacing: 7
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text {
                            text: "Desktop Agent"
                            color: Theme.text
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                        }
                        Item { Layout.fillWidth: true }
                        Keycap {
                            visible: panel.agentHotkeyLabel.length > 0 && panel.agentHotkeyLabel !== "Off"
                            text: panel.agentHotkeyLabel
                            fontSize: 10
                            implicitHeight: 22
                            horizontalPadding: 7
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        GlassButton {
                            objectName: "askCtrlSpeakButton"
                            text: "Ask CtrlSpeak"
                            Accessible.name: "Ask CtrlSpeak floating Agent Bar"
                            primary: true
                            enabled: panel.agentAvailable
                            Layout.fillWidth: true
                            onClicked: backend.action("openAgentBar")
                        }
                        GlassButton {
                            objectName: "openCommandsButton"
                            text: "Assistant"
                            Accessible.name: "Open Assistant and desktop agent settings"
                            implicitWidth: 108
                            onClicked: backend.action("openCommands")
                        }
                    }
                    Rectangle { Layout.fillWidth: true; height: 1; color: "#D2DFFA" }
                    RowLayout {
                        objectName: "trayKeyPhrasesRow"
                        Layout.fillWidth: true
                        spacing: 6
                        Rectangle {
                            width: 7
                            height: 7
                            radius: 3.5
                            color: panel.s.keyPhrasesRuntimeState === "armed" ? Theme.success
                                   : panel.s.keyPhrasesRuntimeState === "error" ? Theme.error
                                   : panel.s.keyPhrasesEnabled ? Theme.warning : Theme.muted
                        }
                        Text {
                            Layout.fillWidth: true
                            text: "Key phrases · " + (panel.s.keyPhrasesRuntimeLabel || (panel.s.keyPhrasesEnabled ? "Armed" : "Off"))
                            font.family: Theme.fontFamily
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            color: Theme.text
                            elide: Text.ElideRight
                        }
                        GlassButton {
                            objectName: "trayKeyPhrasesToggle"
                            text: panel.s.keyPhrasesEnabled ? "Pause" : "Arm"
                            Accessible.name: panel.s.keyPhrasesEnabled ? "Turn off always-on key phrases" : "Enable always-on key phrases"
                            implicitWidth: 62
                            implicitHeight: 28
                            leftPadding: 8
                            rightPadding: 8
                            topPadding: 4
                            bottomPadding: 4
                            enabled: panel.s.keyPhrasesSupported === true && (!!panel.s.keyPhrasesEnabled || panel.s.keyPhrasesRouteReady !== false)
                            onClicked: if (typeof backend.setKeyPhrasesEnabled === "function") backend.setKeyPhrasesEnabled(!panel.s.keyPhrasesEnabled)
                        }
                        GlassButton {
                            objectName: "openKeyPhrasesButton"
                            text: "Setup"
                            Accessible.name: "Open Key Phrases setup"
                            implicitWidth: 64
                            implicitHeight: 28
                            leftPadding: 8
                            rightPadding: 8
                            topPadding: 4
                            bottomPadding: 4
                            onClicked: backend.action("openKeyPhrases")
                        }
                    }
                }
            }
            ColumnLayout {
                visible: !panel.s.sessionActive
                Layout.fillWidth: true; spacing: 9
                RowLayout {
                    Layout.fillWidth: true
                    Text { text: "Hold to Talk"; color: Theme.text; font.family: Theme.fontFamily; font.pixelSize: 13; font.weight: Font.DemiBold }
                    Item { Layout.fillWidth: true }
                    Keycap { text: panel.s.primaryKey || "Right Ctrl" }
                }
                Text { text: "Hold to speak. Release to insert."; color: Theme.muted; font.family: Theme.fontFamily; font.pixelSize: 11 }
                RowLayout {
                    Layout.fillWidth: true; spacing: 8
                    GlassButton { text: "Start hands-free"; enabled: !!panel.s.clientEnabled && !panel.s.captureBusy; Layout.fillWidth: true; primary: true; onClicked: backend.action("startHandsFree") }
                    GlassButton { text: "Start Live"; enabled: !!panel.s.clientEnabled && panel.s.liveSupported && panel.s.liveEnabled && !panel.s.captureBusy; Layout.fillWidth: true; onClicked: backend.action("startLive") }
                }
                Text {
                    Layout.fillWidth: true
                    visible: !panel.s.liveEnabled || !panel.s.liveSupported
                    text: !panel.s.liveSupported ? "Live dictation requires Windows." : "Enable Live in Capture preferences."
                    color: Theme.muted; font.family: Theme.fontFamily; font.pixelSize: 10; wrapMode: Text.WordWrap
                }
            }
            RowLayout {
                visible: !!panel.s.sessionActive
                Layout.fillWidth: true; spacing: 7
                GlassButton { text: panel.s.sessionMuted ? "Resume" : "Mute mic"; Layout.fillWidth: true; onClicked: backend.action("mute") }
                GlassButton { text: "Finish"; enabled: !!panel.s.canFinish; Layout.fillWidth: true; primary: true; onClicked: backend.action("finish") }
                GlassButton { text: "Cancel"; Layout.fillWidth: true; danger: true; onClicked: backend.action("cancel") }
            }
            GlassCard {
                visible: !!panel.s.failedRecording
                Layout.fillWidth: true; implicitHeight: recovery.implicitHeight + 28
                ColumnLayout {
                    id: recovery; x: 14; y: 14; width: parent.width - 28; spacing: 9
                    Text {
                        Layout.fillWidth: true; text: panel.s.failedRecordingStatus || "A recording is available to recover."
                        color: Theme.warning; font.family: Theme.fontFamily; font.pixelSize: 11; wrapMode: Text.WordWrap
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        GlassButton { text: "Retry recording"; enabled: !!panel.s.canRetryFailed; Layout.fillWidth: true; onClicked: backend.action("retryFailed") }
                        GlassButton { text: "Discard"; Layout.fillWidth: true; onClicked: backend.action("discardFailed") }
                    }
                }
            }
            GlassCard {
                visible: (panel.s.pendingCount || 0) > 0
                Layout.fillWidth: true; implicitHeight: held.implicitHeight + 28
                ColumnLayout {
                    id: held; x: 14; y: 14; width: parent.width - 28; spacing: 9
                    Text { text: (panel.s.pendingCount || 0) + " result(s) held safely"; color: Theme.warning; font.family: Theme.fontFamily; font.pixelSize: 12; font.weight: Font.DemiBold }
                    RowLayout {
                        Layout.fillWidth: true
                        GlassButton { text: "Copy pending"; Layout.fillWidth: true; onClicked: backend.action("copyPending") }
                        GlassButton { text: "Discard"; Layout.fillWidth: true; onClicked: backend.action("discardPending") }
                    }
                }
            }
            Rectangle { Layout.fillWidth: true; height: 1; color: "#d8e0f4" }
            GlassButton { objectName: "openCaptureButton"; text: "Open CtrlSpeak"; Layout.fillWidth: true; primary: true; onClicked: backend.action("openCapture") }
            GlassButton { text: "Copy last transcript"; Layout.fillWidth: true; enabled: !!panel.s.lastTextAvailable; onClicked: backend.action("copyLast") }
            RowLayout {
                Layout.fillWidth: true; spacing: 8
                GlassButton { objectName: "openRoutingButton"; text: "Routing"; Layout.fillWidth: true; onClicked: backend.action("openRouting") }
                GlassButton { objectName: "openCorrectionsButton"; text: "Corrections"; Layout.fillWidth: true; onClicked: backend.action("openCorrections") }
            }
            RowLayout {
                Layout.fillWidth: true; spacing: 8
                GlassButton { objectName: "openUpdatesButton"; text: "Updates"; Layout.fillWidth: true; onClicked: backend.action("openUpdates") }
                GlassButton { text: "Quit CtrlSpeak"; Layout.fillWidth: true; danger: true; onClicked: backend.action("quit") }
            }
        }
    }
}

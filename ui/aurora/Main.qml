import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ApplicationWindow {
    id: window
    objectName: "auroraWindow"
    required property var backend
    Binding { target: Theme; property: "reducedMotion"; value: !!window.s.reducedMotion }
    property string currentPage: "Capture"
    readonly property var s: backend ? backend.state : ({})
    readonly property string phaseLabel: s.sessionMuted ? "MUTED" : s.sessionActive ? "ACTIVE" : s.pendingCount > 0 ? "TEXT WAITING" : ({recording:"LISTENING", processing:"PROCESSING", error:"ATTENTION", cancelled:"CANCELLED"})[s.phase] || s.readinessLabel || "READY"
    readonly property var pageNames: ["Capture", "Guide", "Commands", "Key Phrases", "Transcription", "Routing", "Corrections", "Updates", "System"]
    function pageLabel(name) { return name === "Commands" ? "Assistant" : name }
    width: 1280
    height: 810
    minimumWidth: 900
    minimumHeight: 620
    visible: false // The owner fits the native frame to the active work area before showing.
    title: "CtrlSpeak " + (s.version || "0.16.0") + " · Aurora Glass"
    color: Theme.background
    font.family: Theme.fontFamily
    font.pixelSize: 13
    onClosing: function(close) { close.accepted = false; backend.action("hide") }
    Shortcut { sequence: "Escape"; onActivated: window.backend.action("hide") }
    background: Rectangle {
        gradient: Gradient {
            GradientStop { position: 0; color: "#E8EDFF" }
            GradientStop { position: .45; color: "#F5F7FF" }
            GradientStop { position: 1; color: "#E7EEFF" }
        }
    }
    header: Item {
        height: 78
        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 25
            anchors.rightMargin: 25
            spacing: 13
            Image { source: "../../assets/aurora/microphone-tile.png"; Layout.preferredWidth: 43; Layout.preferredHeight: 43; smooth: true }
            Label { text: "CtrlSpeak"; color: Theme.text; font.pixelSize: 27; font.weight: Font.Bold }
            Label { text: "v" + (window.s.version || "0.16.0"); color: Theme.muted; font.pixelSize: 12; Layout.leftMargin: 7 }
            Item { Layout.fillWidth: true }
            Rectangle {
                visible: window.s.keyPhrasesEnabled === true
                implicitWidth: wakeLabel.implicitWidth + 22
                implicitHeight: 31
                radius: 15
                color: window.s.keyPhrasesRuntimeState === "armed" ? "#E4F6F1" : "#FFF3DE"
                Label {
                    id: wakeLabel
                    anchors.centerIn: parent
                    text: "●  WAKE · " + String(window.s.keyPhrasesRuntimeLabel || "ARMED").toUpperCase()
                    color: window.s.keyPhrasesRuntimeState === "armed" ? Theme.success : Theme.warning
                    font.pixelSize: 10
                    font.weight: Font.DemiBold
                }
            }
            Rectangle {
                implicitWidth: stateLabel.implicitWidth + 28
                implicitHeight: 31
                radius: 15
                color: window.s.sessionMuted ? "#FFF1DC" : window.s.phase === "error" ? "#FFF0F2" : "#E7F4F0"
                Label {
                    id: stateLabel
                    anchors.centerIn: parent
                    text: "●  " + window.phaseLabel
                    color: window.s.sessionMuted ? Theme.warning : window.s.phase === "error" ? Theme.error : Theme.success
                    font.pixelSize: 10
                    font.weight: Font.DemiBold
                }
            }
            GlassButton { text: "Hide to tray"; implicitHeight: 35; onClicked: window.backend.action("hide") }
        }
        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: "#D7DFF5" }
    }
    RowLayout {
        anchors.fill: parent
        spacing: 0
        Item {
            Layout.preferredWidth: 184
            Layout.fillHeight: true
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 14
                anchors.topMargin: 24
                spacing: 7
                Repeater {
                    model: window.pageNames
                    Button {
                        id: nav
                        required property string modelData
                        objectName: "navTab-" + modelData
                        Layout.fillWidth: true
                        Layout.preferredHeight: Math.min(44, (window.height - 175)/9)
                        hoverEnabled: true
                        focusPolicy: Qt.StrongFocus
                        text: window.pageLabel(modelData)
                        Accessible.name: window.pageLabel(modelData)
                        Accessible.role: Accessible.PageTab
                        Accessible.selected: window.currentPage === modelData
                        onClicked: window.currentPage = modelData
                        background: Rectangle {
                            radius: 12
                            color: window.currentPage === nav.modelData ? "#D6E1FF" : nav.hovered ? "#E4EBFF" : "transparent"
                            Behavior on color { enabled: !Theme.reducedMotion; ColorAnimation { duration: 120 } }
                            border.color: nav.activeFocus ? Theme.accent : "transparent"
                            border.width: nav.activeFocus ? 2 : 0
                            Rectangle { width: 4; radius: 2; height: 29; anchors.verticalCenter: parent.verticalCenter; color: Theme.accent; visible: window.currentPage === nav.modelData }
                        }
                        contentItem: RowLayout {
                            spacing: 12
                            Image { source: "../../assets/aurora/" + nav.modelData.toLowerCase().replace(/\s+/g, "") + ".svg"; Layout.preferredWidth: 22; Layout.preferredHeight: 22; Layout.leftMargin: 10 }
                            Label { text: window.pageLabel(nav.modelData); color: Theme.text; font.pixelSize: 13; font.weight: window.currentPage === nav.modelData ? Font.DemiBold : Font.Normal; Layout.fillWidth: true }
                        }
                    }
                }
                Item { Layout.fillHeight: true }
                Rectangle { Layout.fillWidth: true; height: 1; color: Theme.outline; Layout.bottomMargin: 8 }
                Label { text: "AURORA GLASS"; color: Theme.muted; font.pixelSize: 10; font.letterSpacing: 1.5; Layout.leftMargin: 10 }
                Label { text: "Your voice. Your flow."; color: Theme.muted; font.pixelSize: 10; Layout.leftMargin: 10; Layout.bottomMargin: 12 }
            }
        }
        Rectangle { Layout.preferredWidth: 1; Layout.fillHeight: true; color: "#DBE3F8" }
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Loader {
                id: contentLoader
                onLoaded: if (window.visible && !Theme.reducedMotion) reveal.restart()
                NumberAnimation {
                    id: reveal
                    target: contentLoader
                    property: "opacity"
                    from: .6; to: 1
                    duration: 100
                    easing.type: Easing.OutCubic
                }
                anchors.fill: parent
                anchors.margins: 17
                sourceComponent: window.currentPage === "Capture" ? captureComponent : window.currentPage === "Guide" ? guideComponent : window.currentPage === "Commands" ? commandsComponent : window.currentPage === "Key Phrases" ? keyPhrasesComponent : settingsComponent
            }
        }
    }
    Component { id: captureComponent; CapturePage { backend: window.backend; onOpenGuide: window.currentPage = "Guide" } }
    Component { id: commandsComponent; CommandsPage { backend: window.backend } }
    Component { id: keyPhrasesComponent; KeyPhrasesPage { backend: window.backend } }
    Component { id: guideComponent; GuidePage { backend: window.backend } }
    Component { id: settingsComponent; SettingsPage { backend: window.backend; pageName: window.currentPage } }
}

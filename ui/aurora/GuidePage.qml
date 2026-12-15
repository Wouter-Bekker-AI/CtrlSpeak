import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Window
import "components"

ScrollView {
    id: guide
    objectName: "guidePage"
    required property var backend
    readonly property var s: backend ? backend.state : ({})
    readonly property var lesson: s.guideLesson || ({})
    readonly property var steps: lesson.steps || []
    property string selectedMode: "hold"
    property int stepIndex: 0
    property real elapsed: 0
    property bool playing: false
    readonly property var currentStep: steps.length ? steps[Math.min(stepIndex, steps.length - 1)] : ({})
    clip: true
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
    onVisibleChanged: if (!visible) playing = false
    Component.onCompleted: {
        if (!steps.length) backend.selectGuide("hold")
        else selectedMode = lesson.mode || "hold"
    }
    function select(mode) { playing = false; stepIndex = 0; elapsed = 0; selectedMode = mode; backend.selectGuide(mode) }
    function keyCode(label) { return ({"Right Ctrl": "ctrl_r", "Left Ctrl": "ctrl_l", "F8": "f8", "F9": "f9", "F10": "f10"})[label] || label }
    function isDown(code) { return (currentStep.keys_down || []).indexOf(code) >= 0 }
    Timer {
        interval: 30
        repeat: true
        running: guide.playing && guide.visible && guide.Window.window !== null && guide.Window.window.visible && guide.steps.length > 0
        onTriggered: {
            guide.elapsed += interval
            if (guide.elapsed >= (guide.currentStep.duration_ms || 1600)) {
                guide.elapsed = 0
                if (guide.stepIndex + 1 < guide.steps.length) guide.stepIndex += 1
                else guide.playing = false
            }
        }
    }
    ColumnLayout {
        width: guide.availableWidth
        spacing: 17
        RowLayout {
            Layout.fillWidth: true
            ColumnLayout {
                Layout.fillWidth: true
                SectionHeading { text: "Find your flow"; font.pixelSize: 26 }
                Label { text: "A guided rehearsal of your shortcuts."; color: Theme.muted; font.pixelSize: 13 }
            }
            Rectangle {
                color: "#E6EFFD"; radius: 16; implicitWidth: simulationLabel.implicitWidth + 26; implicitHeight: 32
                Label { id: simulationLabel; anchors.centerIn: parent; text: "DEMO · NO MICROPHONE"; color: Theme.accent; font.pixelSize: 10; font.weight: Font.DemiBold }
            }
        }
        RowLayout {
            spacing: 10
            Repeater {
                model: [{title: "Hold to Talk", mode: "hold"}, {title: "Hands-free", mode: "hands_free"}, {title: "Live", mode: "live"}]
                GlassButton { required property var modelData; text: modelData.title; primary: guide.selectedMode === modelData.mode; onClicked: guide.select(modelData.mode) }
            }
        }
        GlassCard {
            Layout.fillWidth: true
            implicitHeight: guideBody.implicitHeight + 44
            ColumnLayout {
                id: guideBody
                anchors.fill: parent
                anchors.margins: 22
                spacing: 18
                SectionHeading { text: guide.lesson.title || "Keyboard guide"; font.pixelSize: 22 }
                Label { text: guide.lesson.summary || "Choose a mode to rehearse."; color: Theme.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 242
                    radius: 19
                    gradient: Gradient { GradientStop { position: 0; color: "#EEF0FF" } GradientStop { position: 1; color: "#EAF5FF" } }
                    Image { anchors.fill: parent; anchors.margins: 15; source: "../../assets/aurora/ribbon-loop.png"; fillMode: Image.Stretch; opacity: .40 }
                    ColumnLayout {
                        anchors.centerIn: parent
                        width: parent.width - 38
                        spacing: 18
                        Label { text: guide.currentStep.title || "Ready to practise"; font.pixelSize: 22; font.weight: Font.DemiBold; color: guide.currentStep.state === "muted" ? Theme.warning : Theme.text; horizontalAlignment: Text.AlignHCenter; Layout.fillWidth: true; wrapMode: Text.WordWrap }
                        RowLayout {
                            Layout.alignment: Qt.AlignHCenter
                            spacing: 18
                            Keycap { text: guide.s.secondaryKey || "Left Ctrl"; pressed: guide.isDown(guide.s.secondaryKeyId || guide.keyCode(guide.s.secondaryKey || "Left Ctrl")); implicitWidth: 116; implicitHeight: 54 }
                            Keycap { text: guide.s.primaryKey || "Right Ctrl"; pressed: guide.isDown(guide.s.primaryKeyId || guide.keyCode(guide.s.primaryKey || "Right Ctrl")); implicitWidth: 116; implicitHeight: 54 }
                        }
                        Label { text: guide.currentStep.detail || "Nothing here records or types into another app."; font.pixelSize: 12; color: Theme.muted; horizontalAlignment: Text.AlignHCenter; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    GlassButton { text: guide.playing ? "Pause demo" : "Play demo"; primary: true; onClicked: { if (guide.stepIndex === guide.steps.length - 1) { guide.stepIndex = 0; guide.elapsed = 0 } guide.playing = !guide.playing } }
                    GlassButton { text: "Restart"; onClicked: { guide.stepIndex = 0; guide.elapsed = 0; guide.playing = false } }
                    Item { Layout.fillWidth: true }
                    Label { text: guide.steps.length ? (guide.stepIndex + 1) + " / " + guide.steps.length : ""; color: Theme.muted }
                    GlassButton { text: "Next"; enabled: guide.stepIndex + 1 < guide.steps.length; onClicked: { guide.playing = false; guide.elapsed = 0; guide.stepIndex += 1 } }
                }
                ProgressBar { Layout.fillWidth: true; from: 0; to: Math.max(1, guide.steps.length); value: guide.stepIndex + guide.elapsed / (guide.currentStep.duration_ms || 1600); Accessible.name: "Lesson progress" }
                Label { text: guide.lesson.availability || ""; color: Theme.accent; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                Label { text: guide.lesson.safety || "No real key hooks, recording, text insertion or provider calls run during this lesson."; color: Theme.muted; wrapMode: Text.WordWrap; Layout.fillWidth: true; font.pixelSize: 12 }
            }
        }
    }
}

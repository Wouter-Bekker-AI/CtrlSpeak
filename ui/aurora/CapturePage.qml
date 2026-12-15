import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ScrollView {
    id: page
    objectName: "capturePage"
    required property var backend
    signal openGuide()
    readonly property var s: backend ? backend.state : ({})
    readonly property bool narrow: width < 850
    readonly property bool stackedModes: width < 700
    clip: true
    contentWidth: availableWidth
    ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
    function value(key, fallback) { return s[key] === undefined ? fallback : s[key] }
    function save(key, value) { var update = {}; update[key] = value; backend.savePreferences(update) }
    GridLayout {
        width: page.availableWidth
        columns: page.narrow ? 1 : 2
        columnSpacing: 17
        rowSpacing: 17
        ColumnLayout {
            Layout.fillWidth: true
            Layout.alignment: Qt.AlignTop
            spacing: 14
            RibbonHero {
                id: hero
                objectName: "captureHero"
                Layout.fillWidth: true
                Layout.preferredHeight: page.narrow ? 290 : 360
                title: page.value("title", "Ready to dictate")
                detail: page.value("detail", page.value("microphone", "System microphone"))
                phase: page.value("sessionMuted", false) ? "muted" : page.value("phase", "idle")
                level: page.value("micLevel", 0)
                levelLabel: page.value("microphoneDbfs", false) ? "Mic level  " + page.value("micLevelLabel", "−∞ dBFS") : "Mic level " + Math.round(level) + " / 100"
                reducedMotion: page.value("reducedMotion", false)
            }
            GlassCard {
                visible: page.value("sessionActive", false)
                Layout.fillWidth: true
                implicitHeight: sessionActions.implicitHeight + 26
                tint: page.value("sessionMuted", false) ? "#FFF5E6" : Theme.card
                Flow {
                    id: sessionActions
                    anchors.fill: parent
                    anchors.margins: 13
                    spacing: 8
                    GlassButton { text: page.value("sessionMuted", false) ? "Resume mic" : "Mute mic"; onClicked: page.backend.action("mute") }
                    GlassButton { text: "Finish"; primary: true; onClicked: page.backend.action("finish") }
                    GlassButton { text: "Cancel"; danger: true; onClicked: page.backend.action("cancel") }
                }
            }
            GlassCard {
                visible: page.value("pendingCount", 0) > 0
                Layout.fillWidth: true
                implicitHeight: pendingColumn.implicitHeight + 28
                tint: "#FFF4E4"
                ColumnLayout {
                    id: pendingColumn
                    anchors.fill: parent
                    anchors.margins: 14
                    Label { text: page.value("pendingCount", 0) + " result(s) waiting · review before pasting"; color: Theme.warning; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                    RowLayout {
                        GlassButton { text: "Copy pending"; onClicked: page.backend.action("copyPending") }
                        GlassButton { text: "Discard pending"; onClicked: page.backend.action("discardPending") }
                    }
                }
            }
            GlassCard {
                visible: page.value("failedRecording", false)
                Layout.fillWidth: true
                implicitHeight: recoveryColumn.implicitHeight + 28
                tint: "#FFF0F2"
                ColumnLayout {
                    id: recoveryColumn
                    anchors.fill: parent
                    anchors.margins: 14
                    Label { text: page.value("failedRecordingStatus", "Recording needs attention"); color: Theme.error; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                    RowLayout {
                        GlassButton { text: "Retry recording"; enabled: page.value("canRetryFailed", false); onClicked: page.backend.action("retryFailed") }
                        GlassButton { text: "Discard"; onClicked: page.backend.action("discardFailed") }
                    }
                }
            }
            GridLayout {
                id: modes
                Layout.fillWidth: true
                columns: page.stackedModes ? 1 : 3
                columnSpacing: 10
                rowSpacing: 10
                Repeater {
                    model: [
                        {name: "Hold to Talk", icon: "hold", key: page.value("primaryKey", "Right Ctrl"), hint: "Hold", action: "Guide", command: "guide"},
                        {name: "Hands-free", icon: "hands-free", key: page.value("primaryKey", "Right Ctrl"), hint: "Double-tap", action: "Start hands-free", command: "startHandsFree"},
                        {name: "Live", icon: "live", key: page.value("secondaryKey", "Left Ctrl") + " + " + page.value("primaryKey", "Right Ctrl"), hint: "", action: page.value("liveEnabled", false) ? "Start Live" : "Enable Live", command: "startLive"}
                    ]
                    GlassCard {
                        required property var modelData
                        required property int index
                        objectName: "modeCard" + index
                        Layout.fillWidth: true
                        Layout.preferredHeight: 156
                        Layout.minimumWidth: page.stackedModes ? 200 : 150
                        ColumnLayout {
                            anchors.fill: parent
                            anchors.margins: 13
                            spacing: 5
                            RowLayout {
                                spacing: 9
                                Rectangle {
                                    Layout.preferredWidth: 32
                                    Layout.preferredHeight: 32
                                    radius: 11
                                    color: "#E3EAFF"
                                    Image { source: "../../assets/aurora/" + modelData.icon + ".svg"; anchors.centerIn: parent; width: 22; height: 22 }
                                }
                                Label { text: modelData.name; color: Theme.text; font.pixelSize: page.stackedModes ? 18 : 16; font.weight: Font.Bold; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                            }
                            RowLayout {
                                spacing: 4
                                Layout.fillWidth: true
                                Label { visible: modelData.hint.length > 0; text: modelData.hint; color: Theme.muted; font.pixelSize: 10 }
                                Keycap { text: index === 2 ? page.value("secondaryKey", "Left Ctrl") : page.value("primaryKey", "Right Ctrl"); fontSize: 10; horizontalPadding: 6; implicitHeight: 23 }
                                Label { visible: index === 2; text: "+"; color: Theme.muted; font.pixelSize: 10 }
                                Keycap { visible: index === 2; text: page.value("primaryKey", "Right Ctrl"); fontSize: 10; horizontalPadding: 6; implicitHeight: 23 }
                                Item { Layout.fillWidth: true }
                            }
                            Label { visible: index === 2; text: page.value("liveSupported", false) ? "Opt-in · Windows" : "Requires Windows"; color: Theme.muted; font.pixelSize: 10 }
                            Item { Layout.fillHeight: true }
                            GlassButton {
                                text: modelData.action
                                primary: true
                                enabled: index === 0 || (page.value("clientEnabled", false) && !page.value("captureBusy", false) && (index !== 2 || page.value("liveSupported", false)))
                                Layout.fillWidth: true
                                font.pixelSize: 11
                                implicitHeight: 34
                                leftPadding: 6
                                rightPadding: 6
                                onClicked: {
                                    if (modelData.command === "guide") { page.backend.selectGuide("hold"); page.openGuide() }
                                    else page.backend.action(modelData.command)
                                }
                            }
                        }
                    }
                }
            }
            RowLayout {
                Layout.fillWidth: true
                Layout.topMargin: 3
                Label { text: "Three shortcuts. One effortless flow."; color: Theme.muted; font.pixelSize: 11; Layout.fillWidth: true; wrapMode: Text.WordWrap }
                GlassButton { text: "Animated guide"; font.pixelSize: 11; implicitHeight: 34; onClicked: page.openGuide() }
            }
        }
        GlassCard {
            objectName: "microphoneInspector"
            Layout.preferredWidth: page.narrow ? -1 : 245
            Layout.fillWidth: page.narrow
            Layout.fillHeight: !page.narrow
            Layout.alignment: Qt.AlignTop
            implicitHeight: inspector.implicitHeight + 38
            tint: "#F3F6FF"
            ColumnLayout {
                id: inspector
                anchors.fill: parent
                anchors.margins: 19
                spacing: 12
                SectionHeading { text: "Microphone"; font.pixelSize: 18 }
                GlassComboBox {
                    id: microphone
                    objectName: "microphoneSelector"
                    Layout.fillWidth: true
                    model: page.value("microphones", ["System microphone"])
                    currentIndex: Math.max(0, model.indexOf(page.value("microphone", "System microphone")))
                    displayText: /^System default/i.test(currentText) ? "System microphone" : currentText
                    Accessible.name: "Microphone: " + currentText
                    ToolTip.text: currentText
                    ToolTip.visible: hovered && currentText.length > 0
                    ToolTip.delay: 500
                    onActivated: page.save("microphone", currentText)
                }
                Label { text: page.value("sessionMuted", false) ? "Microphone muted" : hero.levelLabel; color: Theme.muted; font.pixelSize: 12 }
                ProgressBar {
                    Layout.fillWidth: true
                    from: 0; to: 100; value: page.value("sessionMuted", false) ? 0 : page.value("micLevel", 0)
                    Accessible.name: "Microphone level"
                    background: Rectangle { implicitHeight: 9; color: "#DDE4F5"; radius: 4 }
                    contentItem: Item { implicitHeight: 9; Rectangle { width: parent.width * parent.parent.visualPosition; height: parent.height; radius: 4; color: Theme.accent } }
                }
                Rectangle { Layout.fillWidth: true; height: 1; color: Theme.outline; Layout.topMargin: 15; Layout.bottomMargin: 9 }
                SectionHeading { text: "Preferences"; font.pixelSize: 18 }
                GlassCheck { text: "Show floating overlay"; checked: page.value("overlayEnabled", true); Layout.fillWidth: true; onToggled: page.save("overlayEnabled", checked) }
                GlassCheck { text: "Play processing cue"; checked: page.value("audioCuesEnabled", true); Layout.fillWidth: true; onToggled: page.save("audioCuesEnabled", checked) }
                GlassCheck { text: "Reduce motion"; checked: page.value("reducedMotion", false); Layout.fillWidth: true; onToggled: page.save("reducedMotion", checked) }
                Label { text: "Cue volume"; color: Theme.muted; font.pixelSize: 12; Layout.topMargin: 2 }
                GlassSlider { from: 0; to: 100; stepSize: 1; value: page.value("audioCueVolume", 30); Layout.fillWidth: true; Accessible.name: "Processing cue volume"; onMoved: page.save("audioCueVolume", Math.round(value)) }
                Item { Layout.fillHeight: true; Layout.minimumHeight: 8 }
                GlassButton { text: "Refresh microphones"; Layout.fillWidth: true; font.pixelSize: 11; onClicked: page.backend.action("refreshMicrophones") }
                GlassButton { text: "Copy last text"; Layout.fillWidth: true; enabled: page.value("lastTextAvailable", false); onClicked: page.backend.action("copyLast") }
                Label { text: page.value("preferencesStatus", ""); visible: text.length > 0; color: Theme.muted; font.pixelSize: 11; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            }
        }
    }
}

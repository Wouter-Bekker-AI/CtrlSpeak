import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: rail
    required property var entries
    required property int current
    signal selected(int index)
    implicitHeight: 44
    color: "#DFE7FC"
    radius: 15
    border.color: "#D1DBF6"
    readonly property real slotWidth: (width - 8) / Math.max(1, entries.length)
    function moveTo(index) {
        let i = (index + entries.length) % entries.length
        selected(i)
        let item = options.itemAt(i)
        if (item) item.forceActiveFocus(Qt.TabFocusReason)
    }
    Rectangle {
        id: selection
        x: 4 + rail.slotWidth * rail.current
        y: 4
        width: rail.slotWidth
        height: rail.height - 8
        radius: 11
        border.color: "#F9FDFF"
        gradient: Gradient {
            GradientStop { position: 0; color: "white" }
            GradientStop { position: 1; color: "#F8FBFF" }
        }
        Rectangle { anchors.fill: parent; anchors.topMargin: 2; anchors.bottomMargin: -2; radius: 11; color: "#18294392"; z: -1 }
        Behavior on x { enabled: !Theme.reducedMotion; NumberAnimation { duration: 170; easing.type: Easing.OutCubic } }
    }

    Row {
        anchors.fill: parent
        anchors.margins: 4
        Repeater {
            id: options
            model: rail.entries
            Button {
                id: entry
                required property var modelData
                required property int index
                objectName: "agentTab" + index
                readonly property bool chosen: rail.current === index
                width: rail.slotWidth
                height: rail.height - 8
                text: modelData.label
                focusPolicy: Qt.StrongFocus
                hoverEnabled: true
                Accessible.name: text
                Accessible.role: Accessible.PageTab
                Accessible.selected: chosen
                onClicked: rail.selected(index)
                Keys.onLeftPressed: rail.moveTo(index - 1)
                Keys.onRightPressed: rail.moveTo(index + 1)
                Keys.onPressed: function(event) {
                    if (event.key !== Qt.Key_Home && event.key !== Qt.Key_End) return
                    rail.moveTo(event.key === Qt.Key_Home ? 0 : rail.entries.length - 1)
                    event.accepted = true
                }
                background: Rectangle {
                    radius: 11
                    color: entry.hovered && !entry.chosen ? "#70FFFFFF" : "transparent"
                    border.color: entry.visualFocus ? Theme.accent : "transparent"
                    border.width: 2
                }
                contentItem: Item {
                    Row {
                        spacing: 7
                        anchors.centerIn: parent
                        Image {
                            anchors.verticalCenter: parent.verticalCenter
                            width: 17; height: 17
                            sourceSize: Qt.size(34, 34)
                            source: "../../../assets/aurora/" + entry.modelData.icon + ".svg"
                            Accessible.ignored: true
                        }
                        Label {
                            text: entry.text
                            font.family: Theme.fontFamily
                            font.pixelSize: 13
                            font.weight: entry.chosen ? Font.Bold : Font.Medium
                            color: entry.chosen ? "#1348C8" : "#33456E"
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                }
            }
        }
    }
}

import QtQuick

Item {
    id: root
    property var points: []
    Repeater {
        model: root.points
        delegate: Rectangle {
            required property var modelData
            x: modelData.x - width/2; y: modelData.y - height/2
            width: 30; height: 28; radius: 10
            border.width: 2; border.color: "white"
            gradient: Gradient {
                GradientStop { position: 0; color: "#245EE7" }
                GradientStop { position: 1; color: "#3930AE" }
            }
            Text {
                anchors.centerIn: parent
                text: modelData.number; color: "white"
                font.bold: true; font.pixelSize: 15
            }
        }
    }
}

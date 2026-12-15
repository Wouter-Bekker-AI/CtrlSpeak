import QtQuick
Rectangle {
    property color tint: Theme.card
    radius: 20
    border.color: "#FFFFFF"
    border.width: 1
    gradient: Gradient {
        GradientStop { position: 0; color: Qt.lighter(tint, 1.015) }
        GradientStop { position: 1; color: tint }
    }
    Rectangle {
        x: 1; y: 3
        width: parent.width - 2; height: parent.height
        radius: parent.radius
        color: "#0994A6DB"
        z: -1
    }
    Rectangle {
        x: 3; y: 6
        width: parent.width - 6; height: parent.height
        radius: parent.radius
        color: "#04596CB8"
        z: -2
    }
}

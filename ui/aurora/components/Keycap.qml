import QtQuick
Rectangle {
    property string text: ""
    property bool pressed: false
    property real fontSize: 12
    property real horizontalPadding: 9
    implicitWidth: keyLabel.implicitWidth + horizontalPadding * 2
    implicitHeight: 29
    radius: 7
    color: pressed ? "#CEDCFF" : "#EAF0FF"
    border.color: pressed ? Theme.accent : "#CBD6F2"
    border.width: pressed ? 2 : 1
    Text {
        id: keyLabel
        anchors.centerIn: parent
        text: parent.text
        color: Theme.text
        font.family: Theme.fontFamily
        font.pixelSize: parent.fontSize
        font.weight: Font.DemiBold
    }
}

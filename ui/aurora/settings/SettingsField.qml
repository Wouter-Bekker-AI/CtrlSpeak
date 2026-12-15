import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

TextField {
    id: field
    property string fieldLabel: placeholderText
    Layout.fillWidth: true
    implicitHeight: 42
    color: enabled ? Theme.text : Theme.muted
    selectionColor: Theme.accent
    selectedTextColor: "white"
    placeholderTextColor: Theme.muted
    font.family: Theme.fontFamily
    font.pixelSize: 13
    leftPadding: 13
    rightPadding: 13
    selectByMouse: true
    Accessible.name: fieldLabel
    background: Rectangle {
        radius: 10
        color: field.enabled ? "#BFFFFFFF" : "#70E8EDF9"
        border.width: field.activeFocus ? 2 : 1
        border.color: field.activeFocus ? Theme.accent : Theme.outline
    }
}

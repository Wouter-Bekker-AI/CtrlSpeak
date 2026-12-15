import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "../components"

ComboBox {
    id: combo
    property string fieldLabel: ""
    Layout.fillWidth: true
    implicitHeight: 42
    font.family: Theme.fontFamily
    font.pixelSize: 13
    leftPadding: 13
    rightPadding: 30
    Accessible.name: fieldLabel
    background: Rectangle {
        radius: 10
        color: combo.enabled ? "#BFFFFFFF" : "#70E8EDF9"
        border.width: combo.activeFocus ? 2 : 1
        border.color: combo.activeFocus ? Theme.accent : Theme.outline
    }
    contentItem: Text {
        text: combo.displayText
        font: combo.font
        color: combo.enabled ? Theme.text : Theme.muted
        verticalAlignment: Text.AlignVCenter
        elide: Text.ElideRight
    }
    indicator: Text {
        x: combo.width - width - 13
        anchors.verticalCenter: parent.verticalCenter
        text: "⌄"
        color: Theme.muted
        font.pixelSize: 18
    }
    delegate: ItemDelegate {
        width: combo.width
        text: combo.textRole ? (Array.isArray(combo.model) ? modelData[combo.textRole] : model[combo.textRole]) : modelData
        highlighted: combo.highlightedIndex === index
        font: combo.font
        contentItem: Text {
            text: parent.text
            font: combo.font
            color: Theme.text
            elide: Text.ElideRight
            verticalAlignment: Text.AlignVCenter
        }
        background: Rectangle {
            radius: 6
            color: parent.highlighted ? "#DCE6FF" : "transparent"
        }
    }
    popup: Popup {
        y: combo.height + 5
        width: combo.width
        padding: 6
        implicitHeight: Math.min(contentItem.implicitHeight + 12, 300)
        contentItem: ListView {
            clip: true
            implicitHeight: contentHeight
            model: combo.popup.visible ? combo.delegateModel : null
            currentIndex: combo.highlightedIndex
            ScrollIndicator.vertical: ScrollIndicator { }
        }
        background: Rectangle {
            radius: 12
            color: "#FAFCFF"
            border.color: Theme.outline
        }
    }
}

import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "components"

ColumnLayout {
    id: editor
    required property var backend
    readonly property var s: backend ? backend.state : ({})
    property var steps: []
    property string editing: ""
    property string removing: ""
    readonly property var choices: ["next tab", "previous tab", "scroll up", "scroll down", "zoom in", "zoom out"]
    readonly property bool locked: !!(s.commands || {}).busy || !!s.offlinePresentation
    signal practice(string phrase)
    spacing: 13
    function edit(name, items) {
        editing = name
        removing = ""
        aliasBox.text = name
        steps = items.slice()
    }
    onVisibleChanged: if (!visible) removing = ""
    function requestDelete(name) {
        if (removing !== name) {
            removing = name
            return
        }
        // Updating the model destroys the row that emitted the click.
        removing = ""
        backend.deleteWorkflow(name)
    }
    function removeStep(i) {
        let a = steps.slice()
        a.splice(i, 1)
        steps = a
    }
    function titleFor(name) { return name.charAt(0).toUpperCase() + name.slice(1) }
    GlassCard {
        Layout.fillWidth: true
        tint: "#E8EFFF"
        implicitHeight: form.implicitHeight + 34
        ColumnLayout {
            id: form; anchors.fill: parent; anchors.margins: 17; spacing: 9
            RowLayout {
                Layout.fillWidth: true
                Label { text: editor.editing ? "Edit workflow" : "Build a voice shortcut"; font.bold: true; font.pixelSize: 18; color: Theme.text }
                Item { Layout.fillWidth: true }
                Label { text: editor.steps.length + " / 5 steps"; color: Theme.accent; font.bold: true }
            }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                text: "Choose one action for an alias or combine up to five. Each step needs your approval."
            }
            RowLayout {
                Layout.fillWidth: true; spacing: 10
                Label { text: "Say   “Run"; font.bold: true; color: Theme.text }
                TextField {
                    id: aliasBox; objectName: "workflowName"; Layout.fillWidth: true; implicitHeight: 40
                    placeholderText: "reading mode"; color: Theme.text; leftPadding: 12; maximumLength: 36
                    background: Rectangle { color: "white"; radius: 10; border.color: aliasBox.activeFocus ? Theme.accent : Theme.outline }
                }
                Label { text: "”"; font.bold: true; color: Theme.text }
                GlassButton {
                    text: "Example"; implicitHeight: 37
                    enabled: !editor.editing && !editor.steps.length && !aliasBox.text
                    onClicked: { aliasBox.text = "reading mode"; editor.steps = ["next tab", "zoom in"] }
                }
            }
            GridLayout {
                Layout.fillWidth: true; columns: 3; rowSpacing: 6; columnSpacing: 7
                Repeater {
                    model: editor.choices
                    GlassButton {
                        required property string modelData
                        Layout.fillWidth: true; Layout.preferredWidth: 1; implicitHeight: 35
                        enabled: editor.steps.length < 5
                        text: "+  " + editor.titleFor(modelData)
                        onClicked: editor.steps = editor.steps.concat([modelData])
                    }
                }
            }
            Flow {
                Layout.fillWidth: true; spacing: 6
                Repeater {
                    model: editor.steps
                    GlassButton {
                        required property string modelData
                        required property int index
                        text: (index + 1) + "  " + editor.titleFor(modelData) + "   ×"
                        Accessible.name: "Remove step " + (index + 1) + " " + modelData
                        implicitHeight: 33
                        onClicked: editor.removeStep(index)
                    }
                }
            }
            RowLayout {
                Layout.fillWidth: true; spacing: 8
                Label {
                    Layout.fillWidth: true; color: editor.s.workflowFailure ? Theme.error : Theme.muted
                    wrapMode: Text.Wrap
                    text: editor.s.workflowStatus || "Saved only on this computer."
                }
                GlassButton { text: editor.editing ? "Cancel edit" : "Clear"; onClicked: editor.edit("", []) }
                GlassButton {
                    text: editor.editing ? "Save changes" : "Save workflow"; primary: true; objectName: "saveWorkflow"
                    enabled: !editor.locked && !!aliasBox.text.trim() && editor.steps.length > 0
                    onClicked: {
                        if (editor.backend.saveWorkflow(aliasBox.text, editor.steps, editor.editing)) editor.edit("", [])
                    }
                }
            }
        }
    }
    GlassCard {
        Layout.fillWidth: true
        implicitHeight: library.implicitHeight + 36
        ColumnLayout {
            id: library; anchors.fill: parent; anchors.margins: 18; spacing: 12
            Label { text: "Your workflows"; color: Theme.text; font.pixelSize: 17; font.bold: true }
            Label {
                Layout.fillWidth: true; wrapMode: Text.Wrap; color: Theme.muted
                visible: !(editor.s.workflows || []).length
                text: "Try Example above, save it, then say “Run reading mode” in your browser."
            }
            Repeater {
                model: editor.s.workflows || []
                RowLayout {
                    required property var modelData
                    id: row
                    Layout.fillWidth: true; spacing: 6
                    ColumnLayout {
                        Layout.fillWidth: true; Layout.minimumWidth: 40
                        Label { Layout.fillWidth: true; wrapMode: Text.Wrap; text: "Run " + row.modelData.name; color: Theme.text; font.bold: true }
                        Label { Layout.fillWidth: true; wrapMode: Text.Wrap; text: row.modelData.steps.join("  →  "); color: Theme.muted }
                    }
                    GlassButton {
                        text: "Practice"; implicitHeight: 34; visible: editor.removing !== row.modelData.name
                        onClicked: editor.practice("run " + row.modelData.name)
                    }
                    GlassButton {
                        text: editor.removing === row.modelData.name ? "Cancel" : "Edit"; implicitHeight: 34
                        onClicked: {
                            if (editor.removing === row.modelData.name) editor.removing = ""
                            else editor.edit(row.modelData.name, row.modelData.steps)
                        }
                    }
                    GlassButton {
                        text: editor.removing === row.modelData.name ? "Confirm delete" : "Delete"
                        danger: true; implicitHeight: 34; enabled: !editor.locked && !editor.editing
                        onClicked: editor.requestDelete(row.modelData.name)
                    }
                }
            }
        }
    }
}
